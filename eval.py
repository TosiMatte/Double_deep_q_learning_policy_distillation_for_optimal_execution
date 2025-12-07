import os
import re
import json
import argparse
import warnings
import numpy as np
import torch
import yaml
warnings.filterwarnings(
    "ignore",
    message="Gym has been unmaintained since 2022 and does not support NumPy 2.0 amongst other critical functionality.",
)
import env
import sampler
from util import merge_dicts
from tianshou.data import Batch

loader=yaml.FullLoader
loader.add_implicit_resolver("tag:yaml.org,2002:float", re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?|[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)|\.[0-9_]+(?:[eE][-+][0-9]+)?|
[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$""", re.X, ), list("-+0123456789."), )

def get_full_config(config, dir_name):
    while "base" in config:
        base_rel=config.pop("base")
        base_path=os.path.normpath(os.path.join(dir_name, base_rel))
        dir_name=os.path.dirname(base_path)
        with open(base_path, "r") as f:
            base_cfg=yaml.load(f, Loader=loader)
        config=merge_dicts(base_cfg, config)
    return config

def resolve_config_path(raw_cfg):
    if os.path.isabs(raw_cfg):
        return raw_cfg
    project_root=os.path.dirname(os.path.abspath(__file__))
    exp_dir=os.path.join(project_root, "exp")
    return os.path.normpath(os.path.join(exp_dir, raw_cfg))

def build_eval_env(config, device="cpu"):
    env_conf=dict(config["env_conf"])
    test_paths=dict(config["test_paths"])
    io_conf=config["io_conf"]
    env_conf=merge_dicts(env_conf, test_paths)
    env_conf["log"]=False
    test_sampler_conf=dict(test_paths)
    test_sampler_conf["features"]=env_conf["features"]
    test_sampler=getattr(sampler, io_conf["test_sampler"])(test_sampler_conf)
    single_env_cls=getattr(env, env_conf["name"])
    e=single_env_cls(env_conf)
    setattr(e, "sampler", test_sampler)
    return e

def make_greedy_action_fn(policy, device):
    def act_fn(obs):
        obs_batch=np.expand_dims(obs, axis=0)
        batch=Batch(obs=obs_batch)
        with torch.no_grad():
            out=policy(batch)
        act=out.act
        if hasattr(act, "item"):
            return int(act.item())
        else:
            return int(np.asarray(act)[0])
    return act_fn

def manual_eval(config, out_path=None, max_episodes=None, device="cpu"):
    device=torch.device(device)
    if "policy_path" not in config:
        raise RuntimeError("Config must contain 'policy_path' pointing to a saved policy.")
    policy_path=config["policy_path"]
    if not os.path.isabs(policy_path):
        project_root=os.path.dirname(os.path.abspath(__file__))
        policy_path=os.path.join(project_root, policy_path)
    print(f"Loading policy from: {policy_path}")
    policy=torch.load(policy_path, map_location=device, weights_only=False)
    policy.eval()
    env_inst=build_eval_env(config, device=device)
    act_fn=make_greedy_action_fn(policy, device)
    episode_returns=[]
    episode_lens=[]
    episode_idxs=[]
    ffr_list=[]
    pa_list=[]
    obs0_pr_list=[]
    vwap_list=[]
    actions_list=[]
    episode_idx=0
    while True:
        if max_episodes is not None and episode_idx >= max_episodes:
            break
        try:
            obs, info = env_inst.reset()
        except StopIteration:
            print("Sampler exhausted, stopping evaluation.")
            break
        except Exception as e:
            print(f"Env.reset() raised {type(e).__name__}: {e}")
            print("Stopping evaluation loop.")
            break
        done=False
        terminated=False
        truncated=False
        ep_ret=0.0
        ep_len=0
        final_info={}
        while not done:
            act=act_fn(obs)
            step_result=env_inst.step(act)
            if len(step_result)==5:
                obs, rew, terminated, truncated, info=step_result
                done=terminated or truncated
            else:
                obs, rew, done, info=step_result
            ep_ret+=float(rew)
            ep_len+=1
            if done:
                final_info=info or {}
        episode_returns.append(ep_ret)
        episode_lens.append(ep_len)
        episode_idxs.append(episode_idx)
        ffr_list.append(float(final_info.get("ffr", np.nan)))
        pa_list.append(float(final_info.get("PA", np.nan)))
        obs0_pr_list.append(float(final_info.get("obs0_PR", np.nan)))
        vwap_list.append(float(final_info.get("vwap", np.nan)))
        actions = final_info.get("action", [])
        if isinstance(actions, (list, tuple, np.ndarray)):
            actions_list.append(list(actions))
        else:
            actions_list.append([])
        episode_idx+=1
    if len(episode_returns)==0:
        print("Warning: no episodes collected.")
        result={"n/ep": 0, "n/st": 0, "rews": [], "lens": [], "idxs": [], "rew": 0.0, "len": 0.0, "rew_std": 0.0, "len_std": 0.0, "ffr": [], "PA": [], "obs0_PR": [], "vwap": [], "actions": [], }
    else:
        rews=np.array(episode_returns, dtype=float)
        lens=np.array(episode_lens, dtype=float)
        result={"n/ep": int(len(episode_returns)), "n/st": int(lens.sum()), "rews": episode_returns, "lens": episode_lens, "idxs": episode_idxs, "rew": float(rews.mean()), "len": float(lens.mean()),
                "rew_std": float(rews.std()), "len_std": float(lens.std()), "ffr": ffr_list, "PA": pa_list, "obs0_PR": obs0_pr_list, "vwap": vwap_list, "actions": actions_list, }
    if out_path is not None:
        os.makedirs(os.path.dirname(out_path), exist_ok=True)
        with open(out_path, "w") as f:
            json.dump(result, f, indent=4)
        print(f"Saved eval metrics to: {out_path}")
    else:
        print(json.dumps(result, indent=4))
    return result

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=str, required=True, help="Eval YAML (e.g. exp/PPO_b/config.yaml)")
    parser.add_argument("--out", "-o", type=str, default=None, help="Output JSON path (default: <log_dir>/res_manual.json)")
    parser.add_argument("--max-episodes", type=int, default=None, help="Optional cap on number of episodes to run.")
    args=parser.parse_args()
    config_path=resolve_config_path(args.config)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config=yaml.load(f, Loader=loader)
    cfg_dir=os.path.dirname(config_path)
    config=get_full_config(config, cfg_dir)
    if args.out is None:
        log_dir=config["log_dir"]
        os.makedirs(log_dir, exist_ok=True)
        out_path=os.path.join(log_dir, "res_manual.json")
    else:
        out_path=args.out
    device=config.get("resources", {}).get("device", "cpu")
    manual_eval(config, out_path=out_path, max_episodes=args.max_episodes, device=device)
