class Abs_Reward(object):
    def __init__(self, config):
        self.coefficient = config.get("coefficient", 1.0)
    def __call__(self, *args, **kwargs):
        return self.get_reward(*args, **kwargs)
    def get_reward(self, *args, **kwargs):
        raise NotImplementedError
    def isinstant(self):
        raise NotImplementedError

class Instant_Reward(Abs_Reward):
    def isinstant(self):
        return True

class EndEpisode_Reward(Abs_Reward):
    def isinstant(self):
        return False
