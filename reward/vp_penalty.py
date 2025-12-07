import numpy as np
from reward.base import Instant_Reward

class VP_Penalty_small_vec(Instant_Reward):
    def __init__(self, config):
        super().__init__(config)
        self.penalty=config["penalty"]
    def get_reward(self, performance_raise, v_t, target, PA_t=None, ffr=None, **info):
        assert target>0
        v_sum=np.sum(v_t)
        vt_norm=v_sum/target
        reward=performance_raise * v_sum / target
        reward-=self.penalty*(vt_norm**2)
        return self.coefficient*reward/100.0