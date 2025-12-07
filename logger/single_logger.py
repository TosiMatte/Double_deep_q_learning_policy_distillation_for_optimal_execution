import pandas as pd
import numpy as np
import os
from multiprocessing import Queue, Process
import time

def GLR(values):
    pos=[]
    neg=[]
    for i in values:
        if i>0:
            pos.append(i)
        elif i<0:
            neg.append(i)
    return -np.mean(pos)/np.mean(neg)

class DFLogger(object):
    def __init__(self, log_dir, order_dir, writer=None):
        self.order_dir=order_dir+"/"
        self.log_dir=log_dir+"/"
        if not os.path.exists(log_dir):
            os.mkdir(log_dir)
        self.queue=Queue(100000)
        self.raw_log_dir=self.log_dir
    @staticmethod
    def _worker(log_dir, order_dir, queue):
        df_cache={}
        stat_cache={}
        if not os.path.exists(log_dir):
            os.mkdir(log_dir)
        while True:
            info=queue.get(block=True)
            if info=="stop":
                summary={}
                for k, v in stat_cache.items():
                    if not k.startswith("money"):
                        summary[k+"_std"]=np.nanstd(v)
                        summary[k+"_mean"]=np.nanmean(v)
                try:
                    for k in ["PR_sell", "ffr_sell", "PA_sell"]:
                        summary["weighted_"+k]=np.average(stat_cache[k], weights=stat_cache["money_sell"])
                except:
                    pass
                try:
                    for k in ["PR_buy", "ffr_buy", "PA_buy"]:
                        summary["weighted_"+k]=np.average(stat_cache[k], weights=stat_cache["money_buy"])
                except:
                    pass
                try:
                    for k in ["obs0_PR", "ffr", "PA"]:
                        summary["weighted_"+k]=np.average(stat_cache[k], weights=stat_cache["money"])
                except:
                    pass
                if "PA" in stat_cache and len(stat_cache["PA"]) > 0:
                    summary["GLR"]=GLR(stat_cache["PA"])
                else:
                    summary["GLR"]=0.0
                try:
                    summary["GLR_sell"]=GLR(stat_cache["PA_sell"])
                except:
                    pass
                try:
                    summary["GLR_buy"]=GLR(stat_cache["PA_buy"])
                except:
                    pass
                queue.put(summary)
                break
            elif len(info)==0:
                continue
            else:
                df=info.pop("df")
                res=info.pop("res")
                ins=df.index[0][0]
                if ins not in df_cache:
                    df_cache[ins]=([], [], (pd.read_pickle(order_dir+ins+".pkl.target")['amount']!=0).sum(), )
                df_cache[ins][0].append(df)
                df_cache[ins][1].append(res)
                if len(df_cache[ins][0])==df_cache[ins][2]:
                    pd.concat(df_cache[ins][0]).to_pickle(log_dir+ins+".log")
                    pd.concat(df_cache[ins][1]).to_pickle(log_dir+ins+".pkl")
                    del df_cache[ins]
                for k, v in info.items():
                    if k not in stat_cache:
                        stat_cache[k]=[]
                    if hasattr(v, "__len__"):
                        stat_cache[k]+=list(v)
                    else:
                        stat_cache[k].append(v)
    def reset(self):
        while not self.queue.empty():
            self.queue.get()
        assert self.queue.empty()
        self.child=Process(target=self._worker, args=(self.log_dir, self.order_dir, self.queue), daemon=True,)
        self.child.start()
    def set_step(self, step):
        self.log_dir=f"{self.raw_log_dir}{step}/"
        self.reset()
    def __call__(self, infos):
        for info in infos:
            if "env_id" in info:
                info.pop("env_id")
        self.update(infos)
    def update(self, infos):
        for info in infos:
            self.queue.put(info, block=True)
    def summary(self):
        try:
            self.queue.put("stop", block=True)
        except Exception:
            pass
        if hasattr(self, "child") and self.child is not None:
            try:
                self.child.join(timeout=1.0)
            except Exception:
                pass
            try:
                self.child.close()
            except Exception:
                pass
            self.child=None
        if self.queue.qsize()==0:
            return {}
        last_obj=None
        while self.queue.qsize() > 0:
            try:
                last_obj=self.queue.get()
            except Exception:
                last_obj=None
                break
        if isinstance(last_obj, dict):
            return last_obj
        else:
            print("[Logger.summary] Warning: got non-dict from worker:", type(last_obj), last_obj)
            return {}

class InfoLogger:
    def __init__(self, *args, **kwargs):
        self.data={}
    def reset(self):
        self.data={}
    def __call__(self, infos):
        for info in infos:
            if not info:
                continue
            for k, v in info.items():
                if k in ("df", "res"):
                    continue
                if hasattr(v, "__len__") and not isinstance(v, (str, bytes)):
                    for x in v:
                        self.data.setdefault(k, []).append(x)
                else:
                    self.data.setdefault(k, []).append(v)
    def summary(self):
        summary={}
        for k, vals in self.data.items():
            if len(vals)==0:
                continue
            arr=np.asarray(vals, dtype=float)
            summary[k+"_mean"]=float(np.nanmean(arr))
            summary[k+"_std"]=float(np.nanstd(arr))
        return summary
    def set_step(self, step):
        return