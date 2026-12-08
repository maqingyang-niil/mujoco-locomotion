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
                 
                 verbose:int=0):
        super().__init__(verbose)
