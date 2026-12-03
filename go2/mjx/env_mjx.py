import jax
import jax.numpy as jnp
import mujoco
import numpy as np
from pathlib import Path
from go2.envs.commands import CommandRanges
from mujoco import mjx
from go2.envs import gaits as gait_module
from go2.envs import rewards as reward_module

GO2_TORQUE_LIMITS=np.tile([23.7,23.7,45.43],4)
OBS_SCALE_ANG_VEL=0.25
OBS_SCALE_LIN_VEL=2.0
OBS_SCALE_JOINT_VEL=0.05
OBS_SCALE_CMD=jnp.array([2.0,2.0,0.25])
GO2_ROOT=Path(__file__).resolve().parents[1]
PROJ_ROOT=Path(__file__).resolve().parents[2]
FOOT_GEOM_NAMES = ("FL", "FR", "RL", "RR")

def make_torque_actuators(m:mujoco.MjModel)->None:
    '''
    cpu加载的模型中认为ctrl里面是力矩,而gpu加载的模型中认为ctrl里面是目标角度,gpu对应的模型环境
    内置了pd控制器,不需要我来实现。
    所以把gpu模型对应的逻辑统一成了cpu对应的模型的逻辑
    实际上就相当于修改了几个参数,把我们输入进去的力矩以直通模式运行,F=ctrl
    '''
    m.actuator_gaintype[:]=mujoco.mjtGain.mjGAIN_FIXED
    m.actuator_gainprm[:]=0.0
    m.actuator_gainprm[:,0]=1.0
    m.actuator_biastype[:]=mujoco.mjtBias.mjBIAS_NONE
    m.actuator_biasprm[:]=0.0
    m.actuator_ctrllimited[:]=1.0
    m.actuator_ctrlrange[:]=np.stack([-GO2_TORQUE_LIMITS,GO2_TORQUE_LIMITS],axis=1)
    m.actuator_forcelimited[:]=0.0

def quat_rotate_inverse(q,v):
    '''
    把向量从世界坐标系旋转到机器人的本体坐标系上来
    '''
    w=q[0]
    u=q[1:4]
    t=2.0*jnp.cross(u,v)
    return v-w*t+jnp.cross(u,t)

class Go2MJXEnv:
    def __init__(
        self,
        xml_path:str=PROJ_ROOT/"mujoco_menagerie"/"unitree_go2"/"scene_mjx.xml",
        decimation:int=10,
        action_scale:float=0.4,
        kp:float=55.0,
        kd:float=1.4,
        episode_length:int=1000,
        min_base_height:float=0.12,
        max_pitch_roll:float=0.8,
        reset_noise_scale:float=0.1,
        command_ranges:CommandRanges|None=None,
        command_resample_steps:int=250,
        stand_probability:float=0.1,
        max_speed_per_hz:float=0.4,
        max_speed:float=1.0,
        feasibility_margin:float=0.85,
        gait:str="trot",
        reward_weights:dict|None=None,
        lin_vel_sigma:float=0.2,
        ang_vel_sigma:float=0.25,
        randomize_dynamics:bool=False,
        kp_range:tuple=(0.8,1.2),
        kd_range:tuple=(0.8,1.2),
        push_enable:bool=False,
        push_interval_s:tuple=(3.0,7.0),
        push_duration_s:float=0.15,
        push_force:tuple=(-40.0,40.0),
        obs_noise_scale:float=0.0,
    ):
        self.mj_model=mujoco.MjModel.from_xml_path(str(xml_path))
        make_torque_actuators(self.mj_model)
        self.sys=mjx.put_model(self.mj_model)
        self.decimation=decimation
        self.physical_dt=float(self.mj_model.opt.timestep)
        self.dt=self.physical_dt*self.decimation
        self.action_scale=action_scale
        self.kp=kp
        self.kd=kd
        self.episode_length=episode_length
        self.min_base_height=min_base_height
        self.max_pitch_roll=max_pitch_roll
        self.reset_noise_scale=reset_noise_scale
        self.command_resample_steps=command_resample_steps
        self.stand_probability=stand_probability
        self.max_speed_per_hz=max_speed_per_hz
        self.max_speed=max_speed
        self.feasibility_margin=feasibility_margin

        # home是机器人关键帧的状态快照
        key_id=mujoco.mj_name2id(self.mj_model,mujoco.mjtObj.mjOBJ_KEY,"home")
        if key_id<0:
            raise RuntimeError("The MJCF has no 'home' keyframe")
        self.init_qpos=jnp.array(self.mj_model.key_qpos[key_id])
        self.default_joint_pos=self.init_qpos[7:]

        self.n_jnts=self.mj_model.nu
        jnts_ids=self.mj_model.actuator_trnid[:,0]
        ranges=self.mj_model.jnt_range[jnts_ids]
        span=ranges[:,1]-ranges[:,0]
        self.soft_jnt_limits=jnp.array([ranges[:,0]+0.05*span,ranges[:,1]-0.05*span]).T
        self.torque_limits=jnp.array(self.mj_model.actuator_ctrlrange[:,1])

        self.floor_geom_id=mujoco.mj_name2id(self.mj_model,mujoco.mjtObj.mjOBJ_GEOM,"floor")
        self.foot_geom_ids=jnp.array([mujoco.mj_name2id(self.mj_model,mujoco.mjtObj.mjOBJ_GEOM,n)for n in FOOT_GEOM_NAMES])
        self.foot_radius=float(self.mj_model.geom_size[mujoco.mj_name2id(self.mj_model,mujoco.mjtObj.mjOBJ_GEOM,FOOT_GEOM_NAMES[0])][0])
        self.foot_body_ids=jnp.array([int(self.mj_model.geom_bodyid[mujoco.mj_name2id(self.mj_model,mujoco.mjtObj.mjOBJ_GEOM,n)])for n in FOOT_GEOM_NAMES])
        base_id=mujoco.mj_name2id(self.mj_model,mujoco.mjtObj.mjOBJ_BODY,"base")
        self.base_body_id=base_id
        foot_set=set(int(g) for g in self.foot_geom_ids)
        # 从全部的geom中筛选属于base这个刚体，但是不属于脚，并且分配了至少一个碰撞类的geom
        # 第二个判断条件有点多余了
        self.trunk_geom_ids=jnp.array([
            g for g in range(self.mj_model.ngeom)
            if self.mj_model.geom_bodyid[g]==base_id and g not in foot_set
            and self.mj_model.geom_contype[g]!=0
        ])

        offsets,duty=gait_module.gait_params(gait)
        self.gait_offsets=jnp.array(offsets)
        self.gait_duty=jnp.array(duty)

        self.ranges=command_ranges or CommandRanges()
        self.weights=reward_module.resolve_weights(reward_weights)
        self.lin_vel_sigma=lin_vel_sigma
        self.ang_vel_sigma=ang_vel_sigma

        self.randomize_dynamics=randomize_dynamics
        self.kp_range=kp_range
        self.kd_range=kd_range
        self.push_enabled=push_enable
        self.push_interval_s=push_interval_s
        self.push_duration_s=push_duration_s
        self.push_force=push_force
        self.obs_noise_scale=obs_noise_scale
        self.max_episode_steps=episode_length
        num_proj_gravity=3
        num_base_ang_vel=3
        num_base_lin_vel=3
        num_command_vel=3
        num_clock_signal=8
        self.obs_size=(
            num_proj_gravity
            +num_base_ang_vel
            +num_base_lin_vel
            +num_command_vel
            +num_clock_signal
            +self.n_jnts*3
        )
        self.action_size=self.n_jnts

    @property
    def model(self):
        return self.sys

    def sample_command(self,rng:jax.Array):
        '''
        JAX需要显式传递密钥,每次需要多个密钥就需要拆分密钥
        随机生成速度,步频,机身高度控制命令,其中y方向线速度需要放缩0.5倍
        '''
        r=self.ranges
        k1,k2,k3,k4,k5,k6=jax.random.split(rng,6)
        vx=jax.random.uniform(k1,minval=r.lin_vel_x[0],maxval=r.lin_vel_x[1])
        vy=jax.random.uniform(k2,minval=r.lin_vel_y[0],maxval=r.lin_vel_y[1])
        yaw=jax.random.uniform(k3,minval=r.ang_vel_yaw[0],maxval=r.ang_vel_yaw[1])
        freq=jax.random.uniform(k4,minval=r.gait_frequency[0],maxval=r.gait_frequency[1])
        height=jax.random.uniform(k5,minval=r.base_height[0],maxval=r.base_height[1])
        v_max=jnp.minimum(self.max_speed_per_hz*freq,self.max_speed)*self.feasibility_margin
        vx=jnp.clip(vx,-v_max,v_max)
        vy=jnp.clip(vy,-0.5*v_max,0.5*v_max)
        stand=jax.random.uniform(k6)<self.stand_probability
        cmd=jnp.array([vx,vy,yaw])
        small=jnp.linalg.norm(cmd)<0.15
        cmd=jnp.where(stand|small,jnp.zeros(3),cmd)
        return cmd,freq,height

    def _contacts(self,data):
        '''
        有效接触被视为碰撞距离小于0
        先把与地面接触的设为true
        然后取出一对碰撞geom中不是地面的那个geom
        foot hits为碰撞中另一个是足部并且为有效接触的
        '''

        contact=data._impl.contact
        geom=contact.geom
        active=contact.dist<0.0

        g1,g2=geom[:,0],geom[:,1]
        with_floor=(g1==self.floor_geom_id)|(g2==self.floor_geom_id)#接触地面
        other=jnp.where(g1==self.floor_geom_id,g2,g1)#一对接触geom取出不是地面的那个geom
        ground=active&with_floor

        foot_hits=(other[None,:]==self.foot_geom_ids[:,None])&ground[None,:]
        foot_contact=jnp.any(foot_hits,axis=1).astype(jnp.float32)

        is_foot=jnp.any(other[None,:]==self.foot_geom_ids[:,None],axis=0)
        undesired=jnp.sum(ground&~is_foot).astype(jnp.float32)

        is_trunk=jnp.any(other[None,:]==self.trunk_geom_ids[:,None],axis=0)
        trunk=jnp.any(ground&is_trunk)
        return foot_contact,undesired,trunk

    def _feet_vel_xy(self,data):
        '''
        脚所属body的水平速度
        '''
        foot_cvel=data.cvel[self.foot_body_ids]
        ang_vel=foot_cvel[:,:3]
        lin_vel=foot_cvel[:,3:6]
        foot_pos=data.geom_xpos[self.foot_geom_ids]
        foot_body_pos=data.geom_xpos[self.foot_body_ids]
        offset=foot_pos-foot_body_pos
        foot_vel=lin_vel+jnp.cross(ang_vel,offset)
        return foot_vel[:,:2]

    def _obs(self,data,prev_action,cmd,phase,rng=None)->jax.Array:
        '''
        构造observation,包含：
        重力方向:3
        角速度:3
        线速度:3
        关节位置:12
        关节速度:12
        前一个动作:12
        控制命令:3
        脚步时钟:8
        '''
        quat=data.qpos[3:7]
        proj_g=quat_rotate_inverse(quat,jnp.array([0.0,0.0,-1.0]))
        ang_b=quat_rotate_inverse(quat,data.qvel[3:6])
        lin_b=quat_rotate_inverse(quat,data.qvel[0:3])
        foot_clock=gait_module.clock_signal(
            phase,self.gait_offsets
        )
        obs=jnp.concatenate([
            proj_g,
            ang_b*OBS_SCALE_ANG_VEL,
            lin_b*OBS_SCALE_LIN_VEL,
            data.qpos[7:]-self.default_joint_pos,
            data.qvel[6:]*OBS_SCALE_JOINT_VEL,
            prev_action,
            cmd*OBS_SCALE_CMD,
            foot_clock,
        ])
        if self.obs_noise_scale>0.0 and rng is not None:
            obs=obs+jax.random.normal(rng,obs.shape)*self.obs_noise_scale
        return obs

    def reset(self,rng)->dict:
        (rng,
         k_jnt,
         k_h,
         k_yaw,
         k_rp,
         k_v,
         k_w,
         k_jv,
         k_ph,
         k_cmd,
         k_kp,
         k_kd,
         k_push,
         k_obs)=jax.random.split(rng,14)
        # 随机初始状态：关节位置、机身高度、四元数、线速度、角速度、关节速度
        qpos=self.init_qpos
        n=self.reset_noise_scale
        qpos=qpos.at[7:].add(jax.random.uniform(k_jnt,(self.n_jnts,),minval=-n,maxval=n))
        qpos=qpos.at[2].add(jax.random.uniform(k_h,minval=-0.02,maxval=0.05))
        yaw=jax.random.uniform(k_yaw,minval=-jnp.pi,maxval=jnp.pi)
        rp=jax.random.uniform(k_rp,(2,),minval=-0.05,maxval=0.05)
        qpos=qpos.at[3:7].set(_euler_to_quat(rp[0],rp[1],yaw))
        qvel=jnp.zeros(self.mj_model.nv)
        qvel=qvel.at[0:3].set(jax.random.uniform(k_v,(3,),minval=-0.3,maxval=0.3))
        qvel=qvel.at[3:6].set(jax.random.uniform(k_w,(3,),minval=-0.3,maxval=0.3))
        qvel=qvel.at[6:].set(jax.random.uniform(k_jv,(self.n_jnts,),minval=-0.5,maxval=0.5))

        # 重新计算所有派生物理量
        data=mjx.make_data(self.sys).replace(qpos=qpos,qvel=qvel)
        data=mjx.forward(self.sys,data)

        # 防止脚被生成在地面之下
        foot_z=data.geom_xpos[self.foot_geom_ids,2]-self.foot_radius
        lift=jnp.maximum(0.0,0.002-jnp.min(foot_z))
        qpos=qpos.at[2].add(lift)
        data=mjx.forward(self.sys,data.replace(qpos=qpos))

        phase=jax.random.uniform(k_ph)

        cmd,freq,height=self.sample_command(k_cmd)

        prev_action=jnp.zeros(self.n_jnts)

        rand=1.0 if self.randomize_dynamics else 0.0
        kp_scale=1.0+rand*(jax.random.uniform(k_kp,minval=self.kp_range[0],maxval=self.kp_range[1])-1.0)
        kd_scale=1.0+rand*(jax.random.uniform(k_kd,minval=self.kd_range[0],maxval=self.kd_range[1])-1.0)

        push_countdown=jax.random.uniform(k_push,minval=self.push_interval_s[0],maxval=self.push_interval_s[1])

        # 返回值是一个 JAX PyTree的字典
        return dict(
            data=data,
            rng=rng,
            cmd=cmd,
            gait_freq=freq,
            cmd_height=height,
            phase=phase,
            prev_action=prev_action,
            prev_joint_vel=data.qvel[6:],
            feet_air_time=jnp.zeros(4),
            last_contact=jnp.zeros(4),
            step=jnp.array(0,dtype=jnp.int32),
            kp_scale=kp_scale,
            kd_scale=kd_scale,
            push_countdown=push_countdown,
            push_remaining=jnp.array(0.0),
            obs=self._obs(data,prev_action,cmd,phase,k_obs),
            reward=jnp.array(0.0),
            done=jnp.array(0.0),
            truncated=jnp.array(0.0),
        )

    def _update_push(self,data,rng,countdown,remaining):
        '''
        remaining:推力还要持续多少秒
        countdown:还有多少秒加入推力

        在正常情况下,计算fresh的时候,新推力刚刚开始的时候new_countdown会计算一下,刚刚结束的
        时候又会再计算一下,这算是懒惰处理了
        '''
        if not self.push_enabled:
            return data,countdown,remaining

        k_force,k_next=jax.random.split(rng)
        pushing=remaining>0.0
        due=jnp.logical_and(jnp.logical_not(pushing),countdown<=0.0)#是否应该推了
        force=jax.random.uniform(k_force,(3,),minval=self.push_force[0],maxval=self.push_force[1])
        force=force.at[2].multiply(0.25)
        applied=jnp.where(due,force,jnp.where(pushing,data.xfrc_applied[self.base_body_id,:3],jnp.zeros(3)))
        xfrc=data.xfrc_applied.at[self.base_body_id,:3].set(applied)
        new_remaining=jnp.where(due,self.push_duration_s,jnp.maximum(remaining-self.dt,0.0))
        ended=jnp.logical_and(pushing,new_remaining<=0.0)
        fresh=jax.random.uniform(k_next,minval=self.push_interval_s[0],maxval=self.push_interval_s[1])
        new_countdown=jnp.where(jnp.logical_or(due,ended),fresh,jnp.where(pushing,countdown,countdown-self.dt))
        return data.replace(xfrc_applied=xfrc),new_countdown,new_remaining

    def step(self,state,action):
        '''
        解析action
        pd控制decimation步
        整理步态参数
        整理奖励参数,计算奖励
        检测是否提前中断
        '''
        action=jnp.clip(action,-1.0,1.0)
        target=self.default_joint_pos+action*self.action_scale
        rng,k_push,k_obs,k_cmd=jax.random.split(state["rng"],4)
        data,push_countdown,push_remaining=self._update_push(
            state["data"],
            k_push,
            state["push_countdown"],
            state["push_remaining"],
        )
        kp=self.kp*state["kp_scale"]
        kd=self.kd*state["kd_scale"]

        def _pd_step(data,_):
            '''
            data 传递给下一次迭代
            torque 收集起来
            '''
            torque=kp*(target-data.qpos[7:])-kd*data.qvel[6:]
            torque=jnp.clip(torque,-self.torque_limits,self.torque_limits)
            data=mjx.step(self.sys,data.replace(ctrl=torque))
            return data,torque

    
        data,torques=jax.lax.scan(_pd_step,data,None,length=self.decimation)
        last_torque=torques[-1]

        phase=jnp.mod(state["phase"]+state["gait_freq"]*self.dt,1.0)
        desired=gait_module.desired_contact(phase,self.gait_offsets,self.gait_duty)
        contact,undesired,trunk=self._contacts(data)

        first_contact=((contact>0.5)&(state["last_contact"]<0.5)).astype(jnp.float32)

        air_at_landing=state["feet_air_time"]*first_contact
        feet_air_time=jnp.where(contact>0.5,0.0,state["feet_air_time"]+self.dt)# 当前接触地面，置0
        quat=data.qpos[3:7]

        r_state=reward_module.RewardState(
            lin_vel_base=quat_rotate_inverse(quat,data.qvel[0:3]),
            ang_vel_base=quat_rotate_inverse(quat,data.qvel[3:6]),
            proj_gravity=quat_rotate_inverse(quat,jnp.array([0.0,0.0,-1.0])),
            base_height=data.qpos[2],
            joint_pos=data.qpos[7:],
            joint_vel=data.qvel[6:],
            joint_vel_prev=state["prev_joint_vel"],
            default_joint_pos=self.default_joint_pos,
            soft_joint_limits=self.soft_jnt_limits,
            torques=last_torque,
            action_curr=action,
            action_prev=state["prev_action"],
            contact=contact,
            desired_contact=desired,
            foot_air_time=air_at_landing,
            foot_new_contact=first_contact,
            foot_vel_xy=self._feet_vel_xy(data),
            foot_height=data.geom_xpos[self.foot_geom_ids][:,2],
            cmd=state["cmd"],
            cmd_base_height=state["cmd_height"],
            undesired_contacts=undesired,
            dt=self.dt,
            lin_vel_sigma=self.lin_vel_sigma,
            ang_vel_sigma=self.ang_vel_sigma,
            target_swing_time=(1.0-self.gait_duty)/jnp.maximum(state["gait_freq"],1e-3),
        )
        total,terms=reward_module.compute(r_state,self.weights)
        reward=total*self.dt

        # 是否提前结束
        proj_gz=r_state.proj_gravity[2]
        done=(trunk|(data.qpos[2]<self.min_base_height)|(proj_gz>-jnp.cos(self.max_pitch_roll))).astype(jnp.float32)
        step=state["step"]+1
        truncated=(step>=self.max_episode_steps).astype(jnp.float32)

        # 采样动作
        resample=(step%self.command_resample_steps)==0
        new_cmd,new_freq,new_height=self.sample_command(k_cmd)
        cmd=jnp.where(resample,new_cmd,state["cmd"])
        gait_freq=jnp.where(resample,new_freq,state["gait_freq"])
        cmd_height=jnp.where(resample,new_height,state["cmd_height"])

        # 新状态，和reset函数的返回值是一样的字典
        '''
        具体的变化是
        data变化
        phase向前一个dt策略步时间
        prev_action保存当前输入的action,就变成了上一步动作
        prev_joint_vel保存scan最后一步的力矩,就变成了上一步力矩
        step增加1
        obs是物理仿真完成后的新观测
        reward控制步的总奖励
        done机器人是否因摔倒,机身过低,pl过大终止
        truncated是否到达最大步
        '''
        return dict(
            data=data,
            rng=rng,
            cmd=cmd,
            gait_freq=gait_freq,
            cmd_height=cmd_height,
            phase=phase,
            prev_action=action,
            prev_joint_vel=data.qvel[6:],
            feet_air_time=feet_air_time,
            last_contact=contact,
            step=step,
            kp_scale=state["kp_scale"],
            kd_scale=state["kd_scale"],
            push_countdown=push_countdown,
            push_remaining=push_remaining,
            obs=self._obs(data,action,cmd,phase,k_obs),
            reward=reward,
            done=done,
            truncated=truncated,
        ),terms
    
def _euler_to_quat(roll, pitch, yaw):
    cr, sr = jnp.cos(roll * 0.5), jnp.sin(roll * 0.5)
    cp, sp = jnp.cos(pitch * 0.5), jnp.sin(pitch * 0.5)
    cy, sy = jnp.cos(yaw * 0.5), jnp.sin(yaw * 0.5)
    return jnp.array([
        cr * cp * cy + sr * sp * sy,
        sr * cp * cy - cr * sp * sy,
        cr * sp * cy + sr * cp * sy,
        cr * cp * sy - sr * sp * cy,
    ])




if __name__=="__main__":
    import time

    env=Go2MJXEnv()
    batch=2048
    reset=jax.jit(jax.vmap(env.reset))
    step=jax.jit(jax.vmap(env.step))
    keys=jax.random.split(jax.random.PRNGKey(0),batch)
    t0=time.perf_counter()

    state=reset(keys)
    print("reset   :obs %s  compile %.1fs" % (state["obs"].shape,time.perf_counter()-t0))
    action=jnp.zeros((batch,env.action_size))
    t0=time.perf_counter()
    state,terms=step(state,action)
    print("step:   :compile %.1fs" % (time.perf_counter()-t0))
    t0=time.perf_counter()
    n=50
    for _ in range(n):
        state,terms=step(state,action)
    state["obs"].block_until_ready()
    el=time.perf_counter()-t0
    print("throughput: %.0f env-steps/s over %d envs (CPU JAX)"
          % (n * batch / el, batch))
    print("reward    : %s" % state["reward"])
    print("height    : %s" % state["data"].qpos[:, 2])
    print("terms     : %s" % sorted(terms))
