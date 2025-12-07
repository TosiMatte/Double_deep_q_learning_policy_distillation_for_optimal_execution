import numpy as np
import torch
from torch import nn
from tianshou.data import Batch

class PPO_Extractor(nn.Module):
    def __init__(self, hidden_size: int, cnn_shape=None, device: str="cpu", **kwargs):
        super().__init__()
        self.hidden_size=hidden_size
        self.device=torch.device(device)
        self.fc_in = None
    def _unwrap_obs(self, obs):
        if isinstance(obs, Batch):
            if getattr(obs, "obs", None) is not None:
                x=obs.obs
            else:
                x=obs
        else:
            x=obs
        return x
    def _prepare_input(self, obs):
        x=self._unwrap_obs(obs)
        x=np.asarray(x, dtype=np.float32)
        if x.ndim==1:
            x=x[None, :]
        elif x.ndim>=3:
            b=x.shape[0]
            x=x.reshape(b, -1)
        return x
    def _ensure_fc_in(self, in_dim: int):
        if self.fc_in is None:
            self.fc_in=nn.Linear(in_dim, self.hidden_size).to(self.device)
    def forward(self, obs, state=None, info=None):
        x=self._prepare_input(obs)
        x=torch.as_tensor(x, dtype=torch.float32, device=self.device)
        self._ensure_fc_in(x.shape[-1])
        feat=torch.relu(self.fc_in(x))
        return feat, state

class PPO_Actor(nn.Module):
    def __init__(self, extractor: PPO_Extractor, out_shape: int, hidden_size: int, fc_size: int, device: str="cpu", **kwargs):
        super().__init__()
        self.extractor=extractor
        self.device=torch.device(device)
        self.feature=None
        self.head=nn.Sequential(nn.Linear(hidden_size, fc_size), nn.ReLU(), nn.Linear(fc_size, out_shape), ).to(self.device)
    def forward(self, obs, state=None, info=None):
        feat, state=self.extractor(obs, state=state, info=info)
        self.feature=feat
        logits=self.head(feat)
        return logits, state

class PPO_Critic(nn.Module):
    def __init__(self, extractor: PPO_Extractor, hidden_size: int, fc_size: int, device: str="cpu", **kwargs):
        super().__init__()
        self.extractor=extractor
        self.device=torch.device(device)
        self.head=nn.Sequential(nn.Linear(hidden_size, fc_size), nn.ReLU(), nn.Linear(fc_size, 1), ).to(self.device)
    def forward(self, obs, state=None, info=None):
        feat, state=self.extractor(obs, state=state, info=info)
        value=self.head(feat).squeeze(-1)
        return value