import numpy as np
from reward.base import Instant_Reward

class PA_Penalty(Instant_Reward):
    def __init__(self, config):
        super().__init__(config)
        self.penalty = config["penalty"]
    def get_reward(self, performance_raise, v_t, target,  PA_t=None, ffr=None, **info):
        if PA_t is None:
            return 0.0
        assert target>0
        v_sum=np.sum(v_t)
        vt_norm=v_sum/target
        reward=PA_t*v_sum/target
        reward-=self.penalty*(vt_norm**2)
        return self.coefficient*reward/100.0