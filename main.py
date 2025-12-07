import re
import os
import argparse
import yaml
import warnings
from executor import Executor
from util import merge_dicts

warnings.filterwarnings("ignore")
loader=yaml.FullLoader
loader.add_implicit_resolver("tag:yaml.org,2002:float",re.compile(r"""^(?:[-+]?(?:[0-9][0-9_]*)\.[0-9_]*(?:[eE][-+]?[0-9]+)?|[-+]?(?:[0-9][0-9_]*)(?:[eE][-+]?[0-9]+)|\.[0-9_]+(?:[eE][-+][0-9]+)?
|[-+]?[0-9][0-9_]*(?::[0-5]?[0-9])+\.[0-9_]*|[-+]?\.(?:inf|Inf|INF)|\.(?:nan|NaN|NAN))$""", re.X, ), list("-+0123456789."), )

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

def run(config):
    log_dir=config["log_dir"]
    os.makedirs(log_dir, exist_ok=True)
    with open(os.path.join(log_dir, "config"), "w") as f:
        yaml.dump(config, f)
    executor=Executor(**config)
    if config["task"]=="train":
        return executor.train(**config["optim"])
    elif config["task"]=="eval":
        return executor.eval(config["test_paths"]["order_dir"], save_res=True, logdir=os.path.join(log_dir, "test"), )
    else:
        raise ValueError(f"Unknown task: {config['task']}")

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--config", "-c", type=str, required=True)
    args=parser.parse_args()
    print(os.cpu_count())
    config_path=resolve_config_path(args.config)
    if not os.path.exists(config_path):
        raise FileNotFoundError(f"Config file not found: {config_path}")
    with open(config_path, "r") as f:
        config=yaml.load(f, Loader=loader)
    cfg_dir=os.path.dirname(config_path)
    config=get_full_config(config, cfg_dir)
    log_prefix=(os.environ["OUTPUT_DIR"] if "OUTPUT_DIR" in os.environ else os.path.join(os.path.dirname(cfg_dir), "log"))
    config["log_dir"]=os.path.join(log_prefix, config["log_dir"])
    run(config)
