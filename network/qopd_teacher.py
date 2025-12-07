import torch
from torch import nn
from tianshou.data import to_torch, Batch

class Teacher_Extractor(nn.Module):
    def __init__(self, device: str="cpu", feature_size: int=180, **kargs):
        super().__init__()
        self.device=device
        hidden_size=kargs["hidden_size"]
        fc_size=kargs["fc_size"]
        self.cnn_shape=kargs["cnn_shape"]
        time_len, n_channels=self.cnn_shape
        self.n_segments=8
        assert time_len*self.n_segments==240, "Expect 8 segments of 30 steps for teacher extractor"
        self.cnn=nn.Sequential(nn.Conv1d(in_channels=n_channels, out_channels=3, kernel_size=3), nn.ReLU(), )
        conv_out_dim=3*(time_len-2)
        self.raw_fc=nn.Sequential(nn.Linear(conv_out_dim, 64), nn.ReLU(), )
        self.rnn=nn.GRU(64, hidden_size, batch_first=True)
        self.dnn=nn.Sequential(nn.Linear(2, 64), nn.ReLU(), )
        self.rnn2=nn.GRU(64, hidden_size, batch_first=True)
        self.norm_rnn=nn.LayerNorm(hidden_size)
        self.norm_rnn2=nn.LayerNorm(hidden_size)
        self.dropout=nn.Dropout(p=0.1)
        self.fc=nn.Sequential(nn.Linear(hidden_size*2, hidden_size), nn.ReLU(), nn.LayerNorm(hidden_size),  nn.Dropout(p=0.1),  nn.Linear(hidden_size, 32), nn.ReLU(), )
    def forward(self, inp):
        if isinstance(inp, Batch):
            inp=inp.obs
        inp=to_torch(inp, dtype=torch.float32, device=self.device)
        if inp.dim()>2:
            inp=inp.view(inp.shape[0], -1)
        batch_size=inp.shape[0]
        seq_len=inp[:, -1].to(torch.long)
        raw_flat=inp[:, : 6*240].contiguous()
        expected_elems=batch_size*self.n_segments*30*6
        if raw_flat.numel()!=expected_elems:
            raise RuntimeError(
                f"raw_flat.numel()={raw_flat.numel()}, "
                f"but expected {expected_elems}={batch_size}*{self.n_segments}*30*6. "
                f"raw_flat.shape={tuple(raw_flat.shape)}"
            )
        raw_segments=raw_flat.view(batch_size, self.n_segments, 30, 6)
        raw_in=raw_segments.reshape(batch_size*self.n_segments, 30, 6).transpose(1, 2)
        cnn_out=self.cnn(raw_in)
        if torch.isnan(cnn_out).any() or torch.isinf(cnn_out).any():
            raise RuntimeError("NaN/Inf in Teacher_Extractor CNN output")
        cnn_out=cnn_out.reshape(batch_size, self.n_segments, -1)
        rnn_in=self.raw_fc(cnn_out)
        dnn_flat=inp[:, 6*240: -1].contiguous()
        if dnn_flat.size(1) % 2 != 0:
            raise RuntimeError(
                f"dnn_flat dim {dnn_flat.size(1)} not divisible by 2; "
                f"dnn_flat.shape={tuple(dnn_flat.shape)}"
            )
        T=dnn_flat.size(1)//2
        dnn_in=dnn_flat.view(batch_size, T, 2)
        dnn_in=self.dnn(dnn_in)
        rnn_out_all, _=self.rnn(rnn_in)
        rnn2_out_all, _=self.rnn2(dnn_in)
        seq_len=seq_len.clamp(min=0, max=T-1)
        idx=torch.arange(batch_size, device=self.device)
        rnn_out = rnn_out_all[:, -1, :]
        rnn2_out=rnn2_out_all[idx, seq_len]
        rnn_out=self.dropout(self.norm_rnn(rnn_out))
        rnn2_out=self.dropout(self.norm_rnn2(rnn2_out))
        fc_in=torch.cat((rnn_out, rnn2_out), dim=-1)
        feature=self.fc(fc_in)
        return feature

class Teacher_Actor(nn.Module):
    def __init__(self, extractor, out_shape, device=torch.device("cpu"), **kargs):
        super().__init__()
        self.extractor=extractor
        self.layer_out=nn.Sequential(nn.Linear(32, out_shape), nn.Softmax(dim=-1),)
        self.device=device
    def forward(self, obs, state=None, info={}):
        feature=self.extractor(obs)
        out=self.layer_out(feature)
        return out, state

class Teacher_Critic(nn.Module):
    def __init__(self, extractor, out_shape, device=torch.device("cpu"), **kargs):
        super().__init__()
        self.extractor=extractor
        self.value_out=nn.Linear(32, 1)
        self.device=device
    def forward(self, obs, state=None, info={}):
        feature=self.extractor(obs)
        return self.value_out(feature).squeeze(-1)

class TeacherQModel(nn.Module):
    def __init__(self, device: str="cpu", out_shape: int=5, **kargs):
        super().__init__()
        self.device=device
        self.extractor=Teacher_Extractor(device=device, **kargs)
        self.q1_head=nn.Linear(32, out_shape)
        self.q2_head=nn.Linear(32, out_shape)
    def forward(self, obs, state=None, info={}):
        if isinstance(obs, Batch):
            obs=obs.obs
        feature=self.extractor(obs)
        q1=self.q1_head(feature)
        q2=self.q2_head(feature)
        return (q1, q2), state