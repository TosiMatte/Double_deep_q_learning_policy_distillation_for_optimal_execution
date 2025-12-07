from torch import nn
from tianshou.data import Batch
from network.ppo import PPO_Extractor

class RNNQModel(nn.Module):
    def __init__(self, device: str="cpu", out_shape: int=10, **kargs):
        super().__init__()
        self.device=device
        self.extractor=PPO_Extractor(device=device, **kargs)
        self.q1_head=nn.Linear(32, out_shape)
        self.q2_head=nn.Linear(32, out_shape)
    def forward(self, obs, state=None, info={}):
        if isinstance(obs, Batch):
            obs=obs.obs
        feature=self.extractor(obs)
        q1=self.q1_head(feature)
        q2=self.q2_head(feature)
        return (q1, q2), state