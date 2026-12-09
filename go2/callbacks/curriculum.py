import numpy as np
from stable_baselines3.common.callbacks import BaseCallback
from go2.envs.commands import CommandCurriculum, CommandRanges

class CommandCurriculumCallback(BaseCallback):
    def __init__(self,
                 initial_ranges:CommandRanges,
                 final_ranges:CommandRanges,
                 gaits=("trot",),
                 threshold:float=0.85,
                 decay_threshold:float=0.65,
                 step:float=0.05,
                 verbose:int=0):
        super().__init__(verbose)
        self.gaits=tuple(dict.fromkeys(gait for gait in gaits if gait !="stand"))
        if not self.gaits:
            raise ValueError("训练至少需要一种步态")
        self.curriculums={
            gait:CommandCurriculum(
                initial_comm=initial_ranges,
                final_comm=final_ranges,
                threshold=threshold,
                decay_threshold=decay_threshold,
                step=step
            )for gait in self.gaits
        }
        self._scores={gait:[]for gait in self.gaits}
        self._pushed_levels={gait:None for gait in self.gaits}

    '''
    force:是否强制发送
    如果不强制推送,并且当前level没有发生变化,就直接退出
    命令范围通过env_method函数同步到所有的环境
    '''
    def _push_ranges(self,gait,force:bool=False)->None:
        curriculum=self.curriculums[gait]
        level=curriculum.level
        if not force and self._pushed_levels[gait]==level:
            return
        self.training_env.env_method("set_command_ranges",gait,curriculum.ranges)
        self._pushed_levels[gait]=level

    '''
    训练一开始,即使范围一致也强制推送
    '''
    def _on_training_start(self)->None:
        for gait in self.gaits:
            self._push_ranges(gait,True)

    '''
    每次向量环境执行完一个控制步后,从所有环境的info中收集tracking scores
    得到n_env个infos
    '''
    def _on_step(self)->bool:
        for info in self.locals.get("infos",()):
            gait=info.get("gait")
            score=info.get("tracking_score")
            if gait not in self._scores:
                continue
            if score is not None:
                self._scores[gait].append(float(score))
        return True

    def _on_rollout_end(self)->None:
        for gait in self.gaits:
            scores=self._scores[gait]
            if not scores:
                continue

            score=float(np.mean(scores))
            self._scores[gait].clear()
            level=self.curriculums[gait].update(score)

            self.logger.record(f"curriculum/{gait}/tracking_score",score)
            self.logger.record(f"curriculum/{gait}/level",level)
            r=self.curriculums[gait].ranges
            self.logger.record(f"curriculum/{gait}/max_vel_x",r.lin_vel_x[1])
            self.logger.record(f"curriculum/{gait}/max_vel_y",r.lin_vel_y[1])
            self.logger.record(f"curriculum/{gait}/max_yaw_rate",r.ang_vel_yaw[1])

            self._push_ranges(gait)


class TerrainCurriculumCallback(BaseCallback):
    def __init__(self,
                 initial_max_height:float,
                 final_max_height:float,
                 threshold:float=0.85,
                 decay_threshold:float=0.55,
                 step:float=0.05,
                 max_fall_rate:float=0.2,
                 min_episodes:int=32,
                 initial_level:float=0.0,
                 verbose:int=0):
        super().__init__(verbose)
        if initial_max_height<0.0:
            raise ValueError("initial max height 不能小于0")
        if initial_max_height>=final_max_height:
            raise ValueError("final max height 必须大于 initial max height")

        if not 0.0<step<=1.0:
            raise ValueError("step 必须在0和1之间")

        self.initial_max_height=float(initial_max_height)
        self.final_max_height=float(final_max_height)
        self.threshold=float(threshold)
        self.decay_threshold=float(decay_threshold)
        self.max_fall_rate=float(max_fall_rate)
        self.min_episodes=int(min_episodes)
        self.step=float(step)
        self.level=float(np.clip(initial_level,0.0,1.0))
        self._score=[]
        self._episode_count=0
        self._fall_count=0
        self._pushed_level=None

    @property
    def max_height(self)->float:
        return (1.0-self.level)*self.initial_max_height+self.level*self.final_max_height

    @property
    def height_range(self)->tuple:
        return (0.0,self.max_height)

    def _push_range(self,force:bool=False)->None:
        if not force and self._pushed_level==self.level:
            return
        '''
        使用多个并行环境,env_method调用每个环境内部的指定函数
        '''
        self.training_env.env_method("set_terrain_height_range",self.height_range)
        self._pushed_level=self.level

    def _on_training_start(self)->None:
        self._push_range(force=True)

    def _on_step(self)->bool:
        infos=self.locals.get("infos",())
        dones=self.locals.get("dones",np.zeros(len(infos),dtype=bool))
        for done,info in zip(dones,infos):
            score=info.get("tracking_score")
            if score is not None:
                self._score.append(float(score))

            if not done:
                continue

            self._episode_count+=1
            time_limit=info.get("TimeLimit.truncated",False)
            if not time_limit:
                self._fall_count+=1
        return True

    def _on_rollout_end(self)->None:
        if self._episode_count<self.min_episodes:
            return
        mean_score=float(np.mean(self._score)) if self._score else 0.0
        fall_rate=self._fall_count/max(1,self._episode_count)
        old_level=self.level
        if mean_score>=self.threshold and fall_rate<=self.max_fall_rate:
            self.level=min(1.0,self.level+self.step)
        elif mean_score<self.decay_threshold or fall_rate>self.max_fall_rate:
            self.level=max(0.0,self.level-self.step)

        self.logger.record(
            "curriculum/terrain/tracking_score",
            mean_score,
        )
        self.logger.record(
            "curriculum/terrain/fall_rate",
            fall_rate,
        )
        self.logger.record(
            "curriculum/terrain/level",
            self.level,
        )
        self.logger.record(
            "curriculum/terrain/max_height",
            self.max_height,
        )

        self._score.clear()
        self._episode_count = 0
        self._fall_count = 0

        if self.level != old_level:
            self._push_range()
