import os
import json
import random
import numpy as np
import torch
import tianshou as ts
import tqdm
import env
import sampler
import logger
import agent
import network
import policy
from tianshou.utils import tqdm_config, MovAvg
from tianshou.env import DummyVectorEnv
from tianshou.env.venvs import BaseVectorEnv
from torch.utils.tensorboard import SummaryWriter
from tianshou.data import Collector, ReplayBuffer, VectorReplayBuffer
from util import merge_dicts

def get_best_gpu(force=None):
    if force is not None:
        return force
    s=os.popen("nvidia-smi --query-gpu=memory.free --format=csv")
    a=[]
    ss=s.read().replace("MiB", "").replace("memory.free", "").split("\n")
    s.close()
    for i in range(1, len(ss)-1):
        a.append(int(ss[i]))
    best=int(np.argmax(a))
    print("the best GPU is ", best, " with free memories of ", ss[best+1])
    return best

def setup_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)
    random.seed(seed)
    torch.backends.cudnn.deterministic=True

class BaseExecutor(object):
    def __init__(self, log_dir, resources, env_conf, optim=None, policy_conf=None, network_conf=None, policy_path=None, seed=None, ):
        self.log_dir=log_dir
        print(self.log_dir)
        if not os.path.exists(self.log_dir):
            os.makedirs(self.log_dir)
        if resources["device"]=="cuda":
            resources["device"]="cuda:"+str(get_best_gpu())
        self.device=torch.device(resources["device"])
        if seed is not None:
            setup_seed(seed)
        assert (policy_path is not None) or (policy_conf is not None), "Policy must be defined"
        if policy_path:
            self.policy=torch.load(policy_path, map_location=self.device, weights_only=False, )
            if hasattr(self.policy, "actor") and hasattr(self.policy.actor, "extractor"):
                self.policy.actor.extractor.device=self.device
        elif hasattr(agent, policy_conf["name"]):
            policy_conf["config"]=merge_dicts(policy_conf["config"], resources)
            self.policy=getattr(agent, policy_conf["name"])(policy_conf["config"])
        else:
            assert network_conf is not None
            pol_name=policy_conf["name"]
            if pol_name in ["DoubleQPolicy", "DoubleQDistillPolicy"]:
                q_model_cls=getattr(network, network_conf["name"] + "Model")
                q_net=q_model_cls(device=self.device, **network_conf["config"])
                q_net.to(self.device)
                self.optim=torch.optim.Adam(q_net.parameters(), lr=optim["lr"], weight_decay=optim.get("weight_decay", 0.0), )
                if pol_name=="DoubleQPolicy":
                    self.policy=policy.DoubleQPolicy(q_net, self.optim, **policy_conf["config"], )
                else:
                    self.policy=policy.DoubleQDistillPolicy(q_net, self.optim, **policy_conf["config"], )
            else:
                if "extractor" in network_conf.keys():
                    net=getattr(network, network_conf["extractor"]["name"]+"_Extractor")(device=self.device, **network_conf["config"])
                else:
                    net=getattr(network, network_conf["name"]+"_Extractor")(device=self.device, **network_conf["config"])
                net.to(self.device)
                actor=getattr(network, network_conf["name"]+"_Actor")(extractor=net, device=self.device, **network_conf["config"])
                actor.to(self.device)
                critic=getattr(network, network_conf["name"]+"_Critic")(extractor=net, device=self.device, **network_conf["config"])
                critic.to(self.device)
                self.optim=torch.optim.Adam(list(actor.parameters())+list(critic.parameters()), lr=optim["lr"], weight_decay=optim.get("weight_decay", 0.0), )
                self.dist=torch.distributions.Categorical
                try:
                    self.policy=getattr(ts.policy, pol_name)(actor, critic, self.optim, self.dist, **policy_conf["config"], )
                except AttributeError:
                    self.policy=getattr(policy, pol_name)(actor, critic, self.optim, self.dist, **policy_conf["config"], )
        self.writer=SummaryWriter(self.log_dir)

    def train(self, max_epoch, step_per_epoch, repeat_per_collect, collect_per_step, batch_size, iteration=0, global_step=0, early_stopping=5, *args, **kargs, ):
        raise NotImplementedError
    def train_round(self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs):
        raise NotImplementedError
    def eval(self, order_dir, save_res=False, logdir=None, *args, **kargs):
        raise NotImplementedError

class Executor(BaseExecutor):
    def __init__(self, log_dir, resources, env_conf, train_paths, valid_paths, test_paths, io_conf, optim=None, policy_conf=None, network_conf=None, policy_path=None, seed=None, share_memory=False,
                 buffer_size=200000, q_learning=False, *args, **kargs, ):
        super().__init__(log_dir, resources, env_conf, optim, policy_conf, network_conf, policy_path, seed)
        single_env=getattr(env, env_conf["name"])
        env_conf=merge_dicts(env_conf, train_paths)
        env_conf["log"]=False
        self.train_paths=train_paths
        self.valid_paths=valid_paths
        self.test_paths=test_paths
        train_sampler_conf=dict(train_paths)
        train_sampler_conf["features"]=env_conf["features"]
        self.train_sampler=getattr(sampler, io_conf["train_sampler"])(train_sampler_conf)
        test_sampler_conf=dict(test_paths)
        test_sampler_conf["features"]=env_conf["features"]
        self.test_sampler=getattr(sampler, io_conf["test_sampler"])(test_sampler_conf)
        if hasattr(self.train_sampler, "reset"):
            self.train_sampler.reset()
        if hasattr(self.test_sampler, "reset"):
            self.test_sampler.reset()
        num_envs=resources["num_cpus"]
        def make_train_env():
            conf=dict(env_conf)
            e=single_env(conf)
            setattr(e, "sampler", self.train_sampler)
            return e
        self.env=DummyVectorEnv([make_train_env for _ in range(num_envs)])
        if num_envs>1:
            train_buffer=VectorReplayBuffer(total_size=buffer_size, buffer_num=num_envs, )
            test_buffer=VectorReplayBuffer(total_size=buffer_size, buffer_num=num_envs, )
        else:
            train_buffer=ReplayBuffer(buffer_size)
            test_buffer=ReplayBuffer(buffer_size)
        self.train_collector=Collector(self.policy, self.env, buffer=train_buffer, )
        self.test_collector=Collector(self.policy, self.env, buffer=test_buffer, )
        self.train_logger=logger.InfoLogger()
        self.test_logger=getattr(logger, io_conf["test_logger"])
        self.q_learning=q_learning
    def _set_env_sampler(self, sampler_obj):
        try:
            from tianshou.env.venvs import BaseVectorEnv
        except ImportError:
            BaseVectorEnv=None
        if BaseVectorEnv is not None and isinstance(self.env, BaseVectorEnv):
            for w in getattr(self.env, "workers", []):
                target=w.env
                for _ in range(5):
                    if hasattr(target, "gym_env"):
                        target=target.gym_env
                    elif hasattr(target, "env"):
                        target=target.env
                    else:
                        break
                setattr(target, "sampler", sampler_obj)
        else:
            target=self.env
            for _ in range(5):
                if hasattr(target, "gym_env"):
                    target=target.gym_env
                elif hasattr(target, "env"):
                    target=target.env
                else:
                    break
            setattr(target, "sampler", sampler_obj)
    @staticmethod
    def _to_scalar(x):
        if isinstance(x, (int, float)):
            return float(x)
        if isinstance(x, np.generic):
            return x.item()
        if isinstance(x, np.ndarray):
            if x.size==1:
                return float(x.reshape(()))
            else:
                return None
        return None
    def train(self, max_epoch, step_per_epoch, repeat_per_collect, collect_per_step, batch_size, iteration=0, global_step=0, early_stopping=5, train_step_min=0, log_valid=True, *args, **kargs, ):
        best_epoch, best_reward=-1, -1
        stat={}
        early_stop_round=0
        for epoch in range(1, 1+max_epoch):
            with tqdm.tqdm(total=step_per_epoch, desc=f"Epoch #{epoch}", **tqdm_config, ) as t:
                while t.n<t.total:
                    result, losses=self.train_round(repeat_per_collect, collect_per_step, batch_size, iteration)
                    global_step+=result["n/st"]
                    iteration+=1
                    for k, v in result.items():
                        v_scalar=self._to_scalar(v)
                        if v_scalar is not None:
                            self.writer.add_scalar("Train/"+k, v_scalar, global_step=global_step)
                    for k, v in losses.items():
                        v_scalar=self._to_scalar(v)
                        if v_scalar is None:
                            continue
                        if stat.get(k) is None:
                            stat[k]=MovAvg()
                        stat[k].add(v_scalar)
                        self.writer.add_scalar("Train/"+k, stat[k].get(), global_step=global_step)
                    t.update(1)
            if log_valid:
                result=self.eval(self.valid_paths["order_dir"], save_res=False)
                if "rew" in result:
                    v_scalar=self._to_scalar(result["rew"])
                    if v_scalar is not None:
                        self.writer.add_scalar("Valid/rew", v_scalar, global_step=global_step)
            else:
                result={"rew": -np.inf}
            if best_epoch==-1 or best_reward<result["rew"]:
                best_reward=result["rew"]
                best_epoch=epoch
                best_state=self.policy.state_dict()
                early_stop_round=0
                torch.save(self.policy, f"{self.log_dir}/policy_best")
            elif global_step>=train_step_min:
                early_stop_round+=1
            torch.save(self.policy, f"{self.log_dir}/policy_{epoch}")
            print(f"Epoch #{epoch}: valid_rew={result['rew']:.4f}, best={best_reward:.4f}")
            if early_stop_round>=early_stopping:
                print("Early stopping")
                break
        print("\nTesting best policy...")
        self.policy.load_state_dict(best_state)
        result=self.eval(self.test_paths["order_dir"], save_res=True)
        print("Test result:", result)
        return result
    def train_round(self, repeat_per_collect, collect_per_step, batch_size, *args, **kargs):
        self.policy.train()
        self._set_env_sampler(self.train_sampler)
        if not self.q_learning:
            self.train_collector.reset()
        result=self.train_collector.collect(n_episode=collect_per_step)
        result=merge_dicts(result, self.train_logger.summary())
        if not self.q_learning:
            losses=self.policy.update(0, self.train_collector.buffer, batch_size=batch_size, repeat=repeat_per_collect, )
        else:
            losses=self.policy.update(batch_size, self.train_collector.buffer)
        return result, losses
    def eval(self, order_dir, save_res=False, logdir=None, *args, **kargs):
        self.policy.eval()
        self._set_env_sampler(self.train_sampler)
        self.test_collector.reset()
        result=self.test_collector.collect(n_episode=len(self.env))
        buf=self.test_collector.buffer
        ffr_list=[]
        pa_list=[]
        pr_list=[]
        vwap_list=[]
        actions_list=[]
        import numpy as np
        for i in range(len(buf)):
            info = buf[i].info
            if info is None:
                continue
            def get_scalar(batch, key):
                if not hasattr(batch, key):
                    return None
                v=getattr(batch, key)
                if isinstance(v, np.ndarray):
                    if v.shape==():
                        return float(v)
                    elif v.size==1:
                        return float(v.reshape(()))
                    else:
                        return v
                elif np.isscalar(v):
                    return float(v)
                else:
                    return v
            ffr_val=get_scalar(info, "ffr")
            pa_val=get_scalar(info, "PA")
            pr_val=get_scalar(info, "obs0_PR")
            vwap_val=get_scalar(info, "vwap")
            act_val=getattr(info, "action", None)
            if ffr_val is not None:
                ffr_list.append(ffr_val)
            if pa_val is not None:
                pa_list.append(pa_val)
            if pr_val is not None:
                pr_list.append(pr_val)
            if vwap_val is not None:
                vwap_list.append(vwap_val)
            if act_val is not None:
                actions_list.append(np.asarray(act_val).tolist())
        result["ffr"]=np.array(ffr_list, dtype=float) if len(ffr_list) > 0 else []
        result["PA"]=np.array(pa_list, dtype=float) if len(pa_list) > 0 else []
        result["obs0_PR"]=np.array(pr_list, dtype=float) if len(pr_list) > 0 else []
        result["vwap"]=np.array(vwap_list, dtype=float) if len(vwap_list) > 0 else []
        result["actions"]=actions_list
        def to_python(o):
            if isinstance(o, dict):
                return {k: to_python(v) for k, v in o.items()}
            elif isinstance(o, (list, tuple)):
                return [to_python(v) for v in o]
            elif isinstance(o, np.ndarray):
                return o.tolist()
            elif isinstance(o, np.generic):
                return o.item()
            else:
                return o
        result_py=to_python(result)
        if save_res:
            os.makedirs(self.log_dir, exist_ok=True)
            with open(os.path.join(self.log_dir, "res.json"), "w") as f:
                json.dump(result_py, f, indent=4)
        return result_py