import numpy as np
import torch
from torch import nn
import torch.nn.functional as F
from typing import Any, Dict, Optional
import tianshou as ts
from tianshou.data import Batch

class DoubleQPolicy(ts.policy.DQNPolicy):
    def __init__(self, model: nn.Module, optim: torch.optim.Optimizer, *args: Any, **config: Any, ) -> None:
        discount_factor: float=config.pop("discount_factor", 0.99)
        estimation_step: int=config.pop("estimation_step", 1)
        target_update_freq: int=config.pop("target_update_freq", 100)
        self.eps_train: float=config.pop("eps_train", 0.1)
        self.eps_test: float=config.pop("eps_test", 0.0)
        self.max_grad_norm: Optional[float]=config.pop("max_grad_norm", None)
        config.pop("distill_coef", None)
        config.pop("distill_temp", None)
        super().__init__(model=model, optim=optim, discount_factor=discount_factor, estimation_step=estimation_step, target_update_freq=target_update_freq, **config, )
    def forward(self, batch: Batch, state: Optional[Batch]=None, **kwargs: Any, ) -> Batch:
        obs=batch.obs
        info=getattr(batch, "info", None)
        out=self.model(obs, state=state, info=info)
        if isinstance(out, tuple):
            q_or_pair, h=out
        else:
            q_or_pair, h=out, None
        if isinstance(q_or_pair, (tuple, list)) and len(q_or_pair)==2:
            q1, q2=q_or_pair
            q=(q1+q2)/2.0
        else:
            q=q_or_pair
        if not isinstance(q, torch.Tensor):
            raise TypeError(f"Q-network output must be a Tensor, got {type(q)}")
        eps=self.eps_train if self.training else self.eps_test
        greedy_action=q.argmax(dim=-1)
        if eps>0.0:
            rand_mask=torch.rand_like(greedy_action, dtype=torch.float32)<eps
            random_act=torch.randint(low=0, high=q.shape[-1], size=greedy_action.shape, device=q.device, )
            act=torch.where(rand_mask, random_act, greedy_action)
        else:
            act=greedy_action
        return Batch(act=act, state=h, logits=q)
    def learn(self, batch: Batch, **kwargs: Any, ) -> Dict[str, Any]:
        info=super().learn(batch, **kwargs)
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        return info

class DoubleQDistillPolicy(ts.policy.DQNPolicy):
    def __init__(self, model: nn.Module, optim: torch.optim.Optimizer, *args: Any, **config: Any, ) -> None:
        discount_factor: float=config.pop("discount_factor", 0.99)
        estimation_step: int=config.pop("estimation_step", 1)
        target_update_freq: int=config.pop("target_update_freq", 100)
        self.eps_train: float=config.pop("eps_train", 0.1)
        self.eps_test: float=config.pop("eps_test", 0.0)
        self.max_grad_norm: Optional[float]=config.pop("max_grad_norm", None)
        self.distill_coef: float=config.pop("distill_coef", 0.0)
        self.distill_temp: float=config.pop("distill_temp", 1.0)
        teacher_path: Optional[str]=config.pop("teacher_path", None)
        super().__init__(model=model, optim=optim, discount_factor=discount_factor, estimation_step=estimation_step, target_update_freq=target_update_freq, **config, )
        self.teacher=None
        if teacher_path is not None:
            self.teacher=torch.load(teacher_path, map_location=next(model.parameters()).device, weights_only=False, )
            self.teacher.eval()
            for p in self.teacher.parameters():
                p.requires_grad=False
    def forward(self, batch: Batch, state: Optional[Batch]=None, **kwargs: Any, ) -> Batch:
        obs=batch.obs
        info=getattr(batch, "info", None)
        out=self.model(obs, state=state, info=info)
        if isinstance(out, tuple):
            q_or_pair, h=out
        else:
            q_or_pair, h=out, None
        if isinstance(q_or_pair, (tuple, list)) and len(q_or_pair)==2:
            q1, q2=q_or_pair
            q=(q1+q2)/2.0
        else:
            q=q_or_pair
        if not isinstance(q, torch.Tensor):
            raise TypeError(f"Q-network output must be a Tensor, got {type(q)}")
        eps=self.eps_train if self.training else self.eps_test
        greedy_action=q.argmax(dim=-1)
        if eps>0.0:
            rand_mask=torch.rand_like(greedy_action, dtype=torch.float32)<eps
            random_act=torch.randint(low=0, high=q.shape[-1], size=greedy_action.shape, device=q.device, )
            act=torch.where(rand_mask, random_act, greedy_action)
        else:
            act=greedy_action
        return Batch(act=act, state=h, logits=q)
    def sync_weight(self) -> None:
        self.model_old.load_state_dict(self.model.state_dict(), strict=False, )
    def learn(self, batch: Batch, **kwargs: Any, ) -> Dict[str, Any]:
        info=super().learn(batch, **kwargs)
        if self.max_grad_norm is not None:
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
        if self.teacher is not None and self.distill_coef>0.0:
            device=next(self.model.parameters()).device
            obs=batch.obs
            if isinstance(obs, np.ndarray):
                obs=torch.as_tensor(obs, device=device, dtype=torch.float32)
            elif isinstance(obs, torch.Tensor):
                obs=obs.to(device)
            student_batch=Batch(obs=obs)
            s_out=self(student_batch)
            student_q=s_out.logits
            with torch.no_grad():
                t_out=self.teacher(student_batch)
                if hasattr(t_out, "logits"):
                    teacher_q=t_out.logits
                else:
                    teacher_q=t_out[0]
            distill_loss=F.mse_loss(student_q, teacher_q)
            self.optim.zero_grad()
            (distill_loss*self.distill_coef).backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.max_grad_norm)
            self.optim.step()
            info["loss/distill"]=float(distill_loss.detach().cpu().item())
        return info