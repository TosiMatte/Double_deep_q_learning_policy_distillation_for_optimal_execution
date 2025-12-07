from reward.base import EndEpisode_Reward

class FFR_Terminal(EndEpisode_Reward):
    def __init__(self, config):
        super().__init__(config)
        self.target_ffr=config["target_ffr"]
        self.ffr_scale=config["ffr_scale"]
    def get_reward(self, performance_raise, v_t, target, PA_t=None, ffr=None, **info):
        if ffr is None:
            return 0.0
        ratio=ffr/self.target_ffr
        return self.coefficient*ratio*self.ffr_scale