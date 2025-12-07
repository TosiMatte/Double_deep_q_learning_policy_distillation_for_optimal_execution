import torch
from torch import nn
from tianshou.data import to_torch, Batch
from network.ppo import PPO_Extractor


class OPD_Extractor(nn.Module):
    def __init__(self, device: str = "cpu", **kargs):
        super().__init__()
        self.device=device
        self.base_extractor=PPO_Extractor(device=device, **kargs)
    def forward(self, inp):
        if isinstance(inp, Batch):
            inp=inp.obs
        inp=to_torch(inp, dtype=torch.float32, device=self.device)
        x=inp
        feature=self.base_extractor(x)
        if isinstance(feature, tuple):
            feature=feature[0]
        return feature

class OPD_Actor(nn.Module):
    def __init__(self, extractor, out_shape, device=torch.device("cpu"), **kargs):
        super().__init__()
        self.extractor=extractor
        feature_dim=kargs.get("hidden_size", 32)
        self.layer_out=nn.Sequential(nn.Linear(feature_dim, out_shape), nn.Softmax(dim=-1), )
        self.device=device
    def forward(self, obs, state=None, info={}):
        feature=self.extractor(obs)
        out=self.layer_out(feature)
        return out, state

class OPD_Critic(nn.Module):
    def __init__(self, extractor, out_shape, device=torch.device("cpu"), **kargs):
        super().__init__()
        self.extractor=extractor
        feature_dim=kargs.get("hidden_size", 32)
        self.value_out=nn.Linear(feature_dim, 1)
        self.device=device
    def forward(self, obs, state=None, info={}):
        feature=self.extractor(obs)
        return self.value_out(feature).squeeze(-1)

class StudentQModel(nn.Module):
    def __init__(self, device: str = "cpu", out_shape: int = 5, **kargs):
        super().__init__()
        self.device=device
        hidden_size=kargs.get("hidden_size", 64)
        self.extractor=PPO_Extractor(device=device, **kargs)
        self.q1_head=nn.Linear(hidden_size, out_shape)
        self.q2_head=nn.Linear(hidden_size, out_shape)
    def forward(self, obs, state=None, info={}):
        if isinstance(obs, Batch):
            obs=obs.obs
        obs=to_torch(obs, dtype=torch.float32, device=self.device)
        feature=self.extractor(obs)
        if isinstance(feature, tuple):
            feature=feature[0]
        q1=self.q1_head(feature)
        q2=self.q2_head(feature)
        return (q1, q2), state