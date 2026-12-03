from pathlib import Path
import argparse
import time
import jax
import jax.numpy as jnp
from brax.envs.base import Env,State
from go2.envs.commands import ranges_from_config
from go2.mjx.env_mjx import Go2MJXEnv
import os
import yaml
from go2.mjx.domain_randomization import make_randomization_fn
from go2.mjx.export_policy import export
import functools
from brax.training.agents.ppo import networks as ppo_networks
from brax.training.agents.ppo import train as ppo_train
from brax.io import model
GO2_ROOT=Path(__file__).resolve().parents[1]
PROJ_ROOT=Path(__file__).resolve().parents[2]

POLICY_HIDDEN = (512, 256, 128)
VALUE_HIDDEN = (512, 256, 128)

class BraxGo2(Env):
    '''
    继承Brax环境基类,把自己实现的Go2MJXEnv包装成Brax PPO认识的环境接口

    '''
    _OWN_INFO_KEYS = ("rng","cmd","gait_freq","cmd_height","phase",
                      "prev_action","prev_joint_vel","feet_air_time",
                      "last_contact","step","kp_scale","kd_scale",
                      "push_countdown","push_remaining","truncated")


    def __init__(self,env:Go2MJXEnv):
        self.env=env

    @property
    def sys(self):
        return self.env.sys

    @sys.setter
    def sys(self,value):
        self.env.sys=value

    @property
    def observation_size(self):
        return self.env.obs_size

    @property
    def action_size(self):
        return self.env.action_size

    @property
    def backend(self):
        return "mjx"

    def _zero_metrics(self)->dict:
        '''
        metrics是一个训练日志字典,用来存储日志指标,我想记录什么信息
        就可以往metrics中增加什么信息
        '''
        m={"reward":jnp.array(0.0),"height":jnp.array(0.0)}
        for name,weight in self.env.weights.items():
            if weight!=0.0:
                m["rew/"+name]=jnp.array(0.0)
        return m

    def reset(self,rng):
        '''
        调用Go2MJXEnv的reset完成初始化,然后把返回的字典转化成Brax State
        '''
        s=self.env.reset(rng)
        obs=s.pop("obs")
        reward=s.pop("reward")
        done=s.pop("done")
        data=s.pop("data")
        metrics=self._zero_metrics()
        metrics["reward"]=reward
        metrics["height"]=data.qpos[2]
        return State(pipeline_state=data,obs=obs,reward=reward,done=done,metrics=metrics,info=s)

    def step(self,state,action):
        '''
        首先从Brax的state中构造Go2MJXEnv需要的字典,
        然后调用Go2MJXEnv的step函数
        在从返回值中构造state
        '''
        #构造Go2MJXEnv需要的字典
        inner={k:state.info[k] for k in self._OWN_INFO_KEYS}
        inner["data"]=state.pipeline_state
        inner["obs"]=state.obs
        inner["reward"]=state.reward
        inner["done"]=state.done

        # 调用Go2MJXEnv的step函数
        out,terms=self.env.step(inner,action)


        obs = out.pop("obs")
        reward = out.pop("reward")
        done = out.pop("done")
        data = out.pop("data")

        metrics = dict(state.metrics)
        metrics["reward"] = reward
        metrics["height"] = data.qpos[2]

        for name,value in terms.items():
            metrics["rew/"+name] = value*self.env.dt

        info = dict(state.info)
        info.update(out)
        return state.replace(pipeline_state=data, obs=obs, reward=reward,
                             done=done, metrics=metrics, info=info)

def build_env(config_path=None,num_envs_hint=None):
    '''
    创建Go2MJXEnv,在把他包装成Brax能够使用的BraxGo2
    '''
    ranges=None
    weights=None
    if config_path and os.path.exists(config_path):
        with open(config_path) as f:
            cfg=yaml.safe_load(f)

        cmd_cfg=cfg.get("commands",{}) or {}
        ranges=ranges_from_config(cmd_cfg.get("final"))
        weights=(cfg.get("reward")or {}).get("weights")
        env_cfg=cfg.get("environment",{})or {}
    else:
        env_cfg={}

    return BraxGo2(Go2MJXEnv(
        command_ranges=ranges,
        reward_weights=weights,
        randomize_dynamics=env_cfg.get("randomize_dynamics",True),
        push_enable=env_cfg.get("push_enable",True),
        obs_noise_scale=env_cfg.get("obs_noise_scale",0.0),
        episode_length=env_cfg.get("max_episode_steps",1000)
    ))

def main():
    p=argparse.ArgumentParser()
    p.add_argument("--config",type=str,default=GO2_ROOT/"configs"/"training_config.yaml")
    p.add_argument("--timesteps",type=int,default=60_000_000)
    p.add_argument("--num-envs",type=int,default=2048)
    p.add_argument("--num-minibatches",type=int,default=32)
    p.add_argument("--unroll-length",type=int,default=20)
    p.add_argument("--batch-size",type=int,default=64)
    p.add_argument("--num-updates-per-batch",type=int,default=4)
    p.add_argument("--episode-length",type=int,default=1000)
    p.add_argument("--seed",type=int,default=0)
    p.add_argument("--num-evals",type=int,default=20)
    p.add_argument("--out",type=str,default=str(GO2_ROOT/"models"/"go2_mjx_params.pkl"))
    p.add_argument("--no-domain-randomization",action="store_true")
    p.add_argument("--smoke",action="store_true")

    args=p.parse_args()

    if args.smoke:
        args.timesteps=131072
        args.num_envs=256
        args.num_minibatches,args.unroll_length=8,10
        args.batch_size,args.episode_length=32,200

    expected=args.batch_size*args.num_minibatches
    if args.num_envs!=expected:
        raise SystemError("batch size x minibatches 必须和num envs相等")

    print("jax devices",jax.devices(),flush=True)

    if args.smoke:
        print("SMOKE MODE - 只测试，不训练")
    elif jax.devices()[0].platform=="cpu":
        print("没有可用的GPU")

    env=build_env(args.config)

    network_factory=functools.partial(
        ppo_networks.make_ppo_networks,
        policy_hidden_layer_sizes=POLICY_HIDDEN,
        value_hidden_layer_sizes=VALUE_HIDDEN,
    )

    times=[time.perf_counter()]

    def progress(step,metrics):
        times.append(time.perf_counter())
        reward=metrics.get("eval/episode_reward",float("nan"))
        length=metrics.get("eval/avg_episode_length",float("nan"))
        fps=step/max(times[-1]-times[0],1e-9)
        eta = ((args.timesteps - step) / fps / 60.0) if fps > 0 and step else 0.0
        print("step %10d/%d  reward %8.2f  len %7.1f  %7.0f steps/s  eta %5.1f min"
              % (step, args.timesteps, reward, length, fps, eta), flush=True)

    randomization_fn=None
    if not args.no_domain_randomization:
        randomization_fn=make_randomization_fn(env.env)

    make_interface_fn,params,_=ppo_train.train(
        environment=env,
        randomization_fn=randomization_fn,
        num_timesteps=args.timesteps,
        num_envs=args.num_envs,
        episode_length=args.episode_length,
        learning_rate=3e-4,
        entropy_cost=0.002,
        discounting=0.99,
        gae_lambda=0.95,
        clipping_epsilon=0.2,
        num_minibatches=args.num_minibatches,
        num_updates_per_batch=args.num_updates_per_batch,
        unroll_length=args.unroll_length,
        batch_size=args.batch_size,
        normalize_observations=True,
        network_factory=network_factory,
        seed=args.seed,
        num_evals=args.num_evals,
        progress_fn=progress,
    )

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    model.save_params(args.out,params)
    print("saved "+args.out)

    npz=os.path.splitext(args.out)[0]+".npz"
    export(params,npz,env.action_size,meta={
        "source": os.path.basename(args.out), "timesteps": args.timesteps,
        "num_envs": args.num_envs, "seed": args.seed
    })
    print("exported " + npz + "  (evaluate with: python scripts/evaluate.py "
          "--model " + npz + ")", flush=True)

if __name__=="__main__":
    main()