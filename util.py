from sklearn.metrics import roc_auc_score
from tianshou.data import Batch
import numpy as np
import torch
import copy
from typing import Union, Optional
from numbers import Number
from tianshou.data.batch import _parse_value

def nan_weighted_avg(vals, weights, axis=None):
    assert vals.shape==weights.shape, AssertionError(f"{vals.shape} & {weights.shape}")
    vals=vals.copy()
    weights=weights.copy()
    res=(vals*weights).sum(axis=axis)/weights.sum(axis=axis)
    return np.nan_to_num(res, nan=vals[0])

def robust_auc(y_true, y_pred):
    try:
        return roc_auc_score(y_true, y_pred)
    except:
        return np.nan

def merge_dicts(d1, d2):
    merged=copy.deepcopy(d1)
    deep_update(merged, d2, True, [])
    return merged

def deep_update(original, new_dict, new_keys_allowed=False, whitelist=None, override_all_if_type_changes=None, ):
    whitelist=whitelist or []
    override_all_if_type_changes=override_all_if_type_changes or []
    for k, value in new_dict.items():
        if k not in original and not new_keys_allowed:
            raise Exception("Unknown config.yaml.yaml.yaml.yml parameter `{}` ".format(k))
        if isinstance(original.get(k), dict) and isinstance(value, dict):
            if (k in override_all_if_type_changes and "type" in value and "type" in original[k] and value["type"]!=original[k]["type"]):
                original[k]=value
            elif k in whitelist:
                deep_update(original[k], value, True)
            else:
                deep_update(original[k], value, new_keys_allowed)
        else:
            original[k]=value
    return original

def get_seqlen(done_seq):
    seqlen=[]
    length=0
    for i, done in enumerate(done_seq):
        length+=1
        if done:
            seqlen.append(length)
            length=0
    if length>0:
        seqlen.append(length)
    return np.array(seqlen)

def generate_seq(seqlen, list):
    res=[]
    index=0
    maxlen=np.max(seqlen)
    for i in seqlen:
        if isinstance(list, torch.Tensor):
            res.append(torch.cat((list[index : index+i], torch.zeros_like(list[: maxlen-i])), dim=0,))
        else:
            res.append(np.concatenate((list[index : index+i], np.zeros_like(list[: maxlen-i])), axis=0))
        index+=i
    if isinstance(list, torch.Tensor):
        res=torch.stack(res, dim=0)
    else:
        res=np.stack(res, axis=0)
    return res

def sequence_batch(batch):
    seqlen=get_seqlen(batch.done)
    res=Batch()
    for v in batch.keys():
        if v not in ["policy", "info"]:
            res[v]=generate_seq(seqlen, batch[v])
        else:
            res[v]=batch[v]
    res.seqlen=seqlen
    return res

def flatten_seq(seq, seqlen):
    res=[]
    for i, length in enumerate(seqlen):
        res.append(seq[i][:length])
    if isinstance(seq, torch.Tensor):
        res=torch.cat(res, dim=0)
    else:
        res=np.concatenate(res, axis=0)
    return res

def flatten_batch(batch):
    for v in batch.keys():
        if v in ["policy", "info", "seqlen"]:
            continue
        batch[v]=flatten_seq(batch[v], batch.seqlen)
    return batch

def to_numpy(x: Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor])-> Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor]:
    if isinstance(x, torch.Tensor):
        x=x.detach().cpu().numpy()
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k]=to_numpy(v)
    elif isinstance(x, Batch):
        x.to_numpy()
    elif isinstance(x, (list, tuple)):
        try:
            x=to_numpy(_parse_value(x))
        except TypeError:
            x=[to_numpy(e) for e in x]
    else:
        x=np.asanyarray(x)
    return x

def to_torch(x: Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor],dtype: Optional[torch.dtype]=None,device: Union[str, int, torch.device]="cpu",
) -> Union[Batch, dict, list, tuple, np.ndarray, torch.Tensor]:
    if isinstance(x, torch.Tensor):
        if dtype is not None:
            x=x.type(dtype)
        x=x.to(device)
    elif isinstance(x, dict):
        for k, v in x.items():
            x[k]=to_torch(v, dtype, device)
    elif isinstance(x, Batch):
        x.to_torch(dtype, device)
    elif isinstance(x, (np.number, np.bool_, Number)):
        x=to_torch(np.asanyarray(x), dtype, device)
    elif isinstance(x, (list, tuple)):
        try:
            x=to_torch(_parse_value(x), dtype, device)
        except TypeError:
            x=[to_torch(e, dtype, device) for e in x]
    else:
        x=np.asanyarray(x)
        if issubclass(x.dtype.type, (np.bool_, np.number)):
            x = torch.from_numpy(x).to(device)
            if dtype is not None:
                x=x.type(dtype)
        else:
            raise TypeError(f"object {x} cannot be converted to torch.")
    return x

def to_torch_as(x: Union[torch.Tensor, dict, Batch, np.ndarray], y: torch.Tensor) -> Union[dict, Batch, torch.Tensor]:
    assert isinstance(y, torch.Tensor)
    return to_torch(x, dtype=y.dtype, device=y.device)