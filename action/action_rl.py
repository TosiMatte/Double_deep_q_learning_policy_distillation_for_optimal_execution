import warnings
warnings.filterwarnings(
    "ignore",
    message="Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.",
)
import gym
from gym import spaces
from gym.spaces import Discrete
from action.base import Base_Action

class Static_Action(Base_Action):
    def __init__(self, config):
        super().__init__(config)
        self.action_num=config["action_num"]
        self.action_map=config["action_map"]
    def get_space(self):
        return Discrete(self.action_num)
    def get_action(self, action, target, position, **kargs):
        return min(target*self.action_map[action], position)