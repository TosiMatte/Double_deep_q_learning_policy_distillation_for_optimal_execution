import warnings
warnings.filterwarnings(
    "ignore",
    message="Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.",
)
import gym
import time
import torch
import warnings
import numpy as np
from copy import deepcopy
from numbers import Number
from typing import Dict, List, Union, Optional, Callable
from tianshou.policy import BasePolicy
from tianshou.data import Batch, ReplayBuffer, to_numpy
try:
    from tianshou.data import ListReplayBuffer
except ImportError:
    try:
        from tianshou.data.buffer import ListReplayBuffer
    except ImportError:
        class ListReplayBuffer(ReplayBuffer):
            def __init__(self, size: int=100000, **kwargs):
                super().__init__(size=size, **kwargs)
from tianshou.exploration import BaseNoise
try:
    from tianshou.data.collector import _batch_set_item
except ImportError:
    def _batch_set_item(batch, indices, data, env_num):
        batch[indices]=data
from tianshou.env import DummyVectorEnv, BaseVectorEnv

class Collector(object):
    def __init__(self, policy: BasePolicy, env: Union[gym.Env, BaseVectorEnv], testing=False, buffer: Optional[ReplayBuffer]=None,  preprocess_fn: Optional[Callable[..., Batch]]=None,
                 action_noise: Optional[BaseNoise]=None, reward_metric: Optional[Callable[[np.ndarray], float]]=np.sum, ) -> None:
        super().__init__()
        if not isinstance(env, BaseVectorEnv):
            env=DummyVectorEnv([lambda: env])
        self.env=env
        self.env_num=len(env)
        self._ready_env_ids=np.arange(self.env_num)
        self.is_async=env.is_async
        self.testing=testing
        self._cached_buf=[ListReplayBuffer() for _ in range(self.env_num)]
        self.buffer=buffer
        self.policy=policy
        self.preprocess_fn=preprocess_fn
        self.process_fn=policy.process_fn
        self._action_noise=action_noise
        self._rew_metric=reward_metric or Collector._default_rew_metric
    @staticmethod
    def _default_rew_metric(x: Union[Number, np.number]) -> Union[Number, np.number]:
        assert np.asanyarray(x).size==1, "Please specify the reward_metric " "since the reward is not a scalar."
        return x
    def reset(self) -> None:
        self.data=Batch(state={}, obs={}, act={}, rew={}, done={}, info={}, obs_next={}, policy={})
        self.reset_env()
        self.reset_buffer()
        self.reset_stat()
        if self._action_noise is not None:
            self._action_noise.reset()
    def reset_stat(self) -> None:
        self.collect_time, self.collect_step, self.collect_episode=0.0, 0, 0
    def reset_buffer(self) -> None:
        if self.buffer is not None:
            self.buffer.reset()
    def get_env_num(self) -> int:
        return self.env_num
    def reset_env(self):
        if isinstance(self.env, BaseVectorEnv):
            envs=getattr(self.env, "envs", None)
            if envs is None:
                try:
                    envs=[w.env for w in self.env.workers]
                except AttributeError:
                    envs=[]
            for e in envs:
                if hasattr(e, "reset_sampler"):
                    e.reset_sampler()
        else:
            if hasattr(self.env, "reset_sampler"):
                self.env.reset_sampler()
    def _reset_state(self, id: Union[int, List[int]]) -> None:
        state=self.data.state
        if isinstance(state, torch.Tensor):
            state[id].zero_()
        elif isinstance(state, np.ndarray):
            state[id]=None if state.dtype==np.object else 0
        elif isinstance(state, Batch):
            state.empty_(id)
    def collect(self, n_step: Optional[int]=None, n_episode: Optional[Union[int, List[int]]]=None, random: bool=False, render: Optional[float]=None, log_fn=None, no_grad: bool=True, ) -> Dict[str, float]:
        assert((n_step is not None and n_episode is None and n_step>0) or (n_step is None and n_episode is not None and np.sum(n_episode)>0) or self.testing),\
            "Only one of n_step or n_episode is allowed in Collector.collect, " f"got n_step={n_step}, n_episode={n_episode}."
        start_time=time.time()
        step_count=0
        step_time=0.0
        reset_time=0.0
        model_time=0.0
        episode_count=np.zeros(self.env_num)
        finished_env_ids=[]
        rewards=[]
        whole_data=Batch()
        if isinstance(n_episode, list):
            assert len(n_episode)==self.get_env_num()
            finished_env_ids=[i for i in self._ready_env_ids if n_episode[i]<=0]
            self._ready_env_ids=np.array([x for x in self._ready_env_ids if x not in finished_env_ids])
        while True:
            if step_count>=100000 and episode_count.sum()==0:
                warnings.warn("There are already many steps in an episode. " "You should add a time limitation to your environment!", Warning, )
            is_async=self.is_async or len(finished_env_ids) > 0
            if is_async:
                whole_data=self.data
                self.data=self.data[self._ready_env_ids]
            last_state=self.data.state
            if isinstance(last_state, Batch) and last_state.is_empty():
                last_state=None
            self.data.update(state=Batch(), obs_next=Batch(), policy=Batch())
            start=time.time()
            if random:
                spaces=self._action_space
                result=Batch(act=[spaces[i].sample() for i in self._ready_env_ids])
            else:
                if no_grad:
                    with torch.no_grad():
                        result=self.policy(self.data, last_state)
                else:
                    result=self.policy(self.data, last_state)
            model_time+=time.time()-start
            state=result.get("state", Batch())
            if state is None:
                state=Batch()
            self.data.update(state=state, policy=result.get("policy", Batch()))
            if not (isinstance(state, Batch) and state.is_empty()):
                self.data.policy._state=self.data.state
            self.data.act=to_numpy(result.act)
            if self._action_noise is not None:
                assert isinstance(self.data.act, np.ndarray)
                self.data.act+=self._action_noise(self.data.act.shape)
            start=time.time()
            if not is_async:
                obs_next, rew, done, info=self.env.step(self.data.act)
                if log_fn:
                    log_fn(info)
            else:
                _batch_set_item(whole_data, self._ready_env_ids, self.data, self.env_num)
                obs_next, rew, done, info=self.env.step(self.data.act, id=self._ready_env_ids)
                self._ready_env_ids=np.array([i["env_id"] for i in info])
                self.data = whole_data[self._ready_env_ids]
                if log_fn:
                    log_fn(info)
            step_time+=time.time()-start
            self.data.update(obs_next=obs_next, rew=rew, done=done, info=[{} for i in info])
            if render:
                self.env.render()
                time.sleep(render)
            if self.preprocess_fn:
                result = self.preprocess_fn(**self.data)
                self.data.update(result)
            for j, i in enumerate(self._ready_env_ids):
                if self.buffer is None:
                    self._cached_buf[i].add(obs=0, act=0, rew=rew[j], done=0)
                else:
                    self._cached_buf[i].add(**self.data[j])
                if done[j]:
                    if not (isinstance(n_episode, list) and episode_count[i]>=n_episode[i]):
                        episode_count[i]+=1
                        rewards.append(self._rew_metric(np.sum(self._cached_buf[i].rew, axis=0)))
                        step_count+=len(self._cached_buf[i])
                        if self.buffer is not None:
                            self.buffer.update(self._cached_buf[i])
                        if isinstance(n_episode, list) and episode_count[i]>=n_episode[i]:
                            finished_env_ids.append(i)
                    self._cached_buf[i].reset()
                    self._reset_state(j)
            obs_next=self.data.obs_next
            start=time.time()
            if sum(done):
                env_ind_local=np.where(done)[0].tolist()
                env_ind_global=self._ready_env_ids[env_ind_local]
                obs_reset, stop_id=self.env.reset(env_ind_global)
                _ready_env_ids=self._ready_env_ids.tolist()
                for i in stop_id:
                    finished_env_ids.append(i)
                if len(env_ind_local) > 0:
                    if self.preprocess_fn:
                        obs_reset=self.preprocess_fn(obs=obs_reset).get("obs", obs_reset)
                    obs_next[env_ind_local]=obs_reset
            reset_time+=time.time()-start
            self.data.obs=obs_next
            if is_async:
                whole_data=deepcopy(whole_data)
                _batch_set_item(whole_data, self._ready_env_ids, self.data, self.env_num)
                self.data=whole_data
            self._ready_env_ids=np.array([x for x in self._ready_env_ids if x not in finished_env_ids])
            if n_step:
                if step_count >= n_step:
                    break
            else:
                if isinstance(n_episode, int) and episode_count.sum()>=n_episode:
                    break
                if isinstance(n_episode, list) and (episode_count>=n_episode).all():
                    break
            if len(self._ready_env_ids)==0 and self.testing:
                break
        self._ready_env_ids=np.array(self._ready_env_ids.tolist()+finished_env_ids)
        episode_count=sum(episode_count)
        duration=max(time.time()-start_time, 1e-9)
        self.collect_step+=step_count
        self.collect_episode+=episode_count
        self.collect_time+=duration
        return {"n/ep": episode_count, "n/st": step_count, "v/st": step_count/duration, "v/ep": episode_count/duration, "t/st": step_time/step_count, "t/re": reset_time/episode_count,
                "t/mo": model_time/step_count, "rew": np.mean(rewards), "rew_std": np.std(rewards), "len": step_count/episode_count, }