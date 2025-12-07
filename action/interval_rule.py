import numpy as np
from gym.spaces import Box
from action.base import Base_Action

class Rule_Static_Interval(Base_Action):
    def get_space(self):
        return Box(0, np.inf, shape=(), dtype=np.float32)
    def get_action(self, action, target, position, interval_num, interval, **kargs):
        return target/(interval_num) * action

class Rule_Dynamic_Interval(Base_Action):
    def get_space(self):
        return Box(0, np.inf, shape=(), dtype=np.float32)
    def get_action(self, action, target, position, interval_num, interval, **kargs):
        return position/(interval_num-interval)*action