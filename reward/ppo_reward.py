from reward.base import Abs_Reward

class PPO_Reward(Abs_Reward):
    def __init__(self, *args, **kwargs):
        pass
    def isinstant(self):
        return False
    def get_reward(self, performance_raise, ffr, this_tt_ratio, is_buy):
        if is_buy:
            edge=1.0-this_tt_ratio
        else:
            edge=this_tt_ratio-1.0
        if edge<-0.1:
            return -1.0
        elif edge<=0.1:
            return 0.0
        else:
            return 1.0