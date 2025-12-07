import warnings
warnings.filterwarnings(
    "ignore",
    message="Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.",
)
import gym
import numpy as np
from gym.spaces import Box
from action.base import Base_Action

class Rule_Dynamic(Base_Action):
    def get_space(self):
        return Box(0, np.inf, shape=(), dtype=np.float32)
    def get_action(self, action, target, position, max_step_num, t, **kargs):
        return position/(max_step_num-(t+1))*action

class Rule_Static(Base_Action):
    def get_space(self):
        return Box(0, np.inf, shape=(), dtype=np.float32)
    def get_action(self, action, target, position, max_step_num, t, **kargs):
        return target/max_step_num*action