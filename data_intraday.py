import os
import argparse
from typing import Tuple, List
import numpy as np
import pandas as pd

n_steps=240
features_name=["open", "high", "low", "close", "typical_price", "volume"]

def load_intraday_csv(path: str) -> pd.DataFrame:
    df=pd.read_csv(path, header=None, names=["date", "time", "open", "high", "low", "close", "volume"], )
    df["datetime"]=pd.to_datetime(df["date"]+" "+df["time"], format="%m/%d/%Y %H:%M", )
    df=df.sort_values("datetime").reset_index(drop=True)
    df["date_only"]=df["datetime"].dt.date
    return df

def compute_features(df_day: pd.DataFrame) -> pd.DataFrame:
    d=df_day.copy()
    d["typical_price"]=(d["high"]+d["low"]+d["close"])/3.0
    vol_mean=d["volume"].mean()
    vol_std=d["volume"].std() if d["volume"].std()>0 else 1.0
    d["volume"]=(d["volume"]-vol_mean)/vol_std
    return d

def build_daily_tensor(df: pd.DataFrame,n_steps: int=n_steps, min_minutes: int=None, ) -> Tuple[np.ndarray, List[pd.Timestamp]]:
    if min_minutes is None:
        min_minutes=n_steps
    X_list=[]
    date_list=[]
    for date, df_day in df.groupby("date_only"):
        df_day=df_day.sort_values("datetime")
        if len(df_day)<min_minutes:
            continue
        df_day=df_day.iloc[:n_steps].reset_index(drop=True)
        df_feat=compute_features(df_day)
        X_day=np.stack([df_feat["open"].values, df_feat["high"].values, df_feat["low"].values, df_feat["close"].values, df_feat["typical_price"].values, df_feat["volume"].values, ],
                       axis=-1, ).astype(np.float32)
        if X_day.shape[0]!=n_steps:
            continue
        X_list.append(X_day)
        date_list.append(date)
    if not X_list:
        raise RuntimeError("No valid days found with at least n_steps minutes.")
    X=np.stack(X_list, axis=0)
    return X, date_list

def save_daily_tensor(X: np.ndarray, dates: List[pd.Timestamp], out_dir: str, prefix: str="ibm", ) -> None:
    os.makedirs(out_dir, exist_ok=True)
    x_path=os.path.join(out_dir, f"{prefix}_features.npy")
    d_path=os.path.join(out_dir, f"{prefix}_dates.npy")
    np.save(x_path, X)
    dates_arr=np.array([str(d) for d in dates])
    np.save(d_path, dates_arr)
    print(f"Saved features to: {x_path} (shape={X.shape})")
    print(f"Saved dates to: {d_path} (len={len(dates)})")

def main():
    parser=argparse.ArgumentParser(description="Prepare IBM intraday data for OPD env.")
    parser.add_argument("--csv", type=str, required=True, help="Path to raw IBM minute CSV")
    parser.add_argument("--out-dir", type=str, default="./prepared_data", help="Directory to save numpy tensors", )
    parser.add_argument("--steps", type=int, default=n_steps, help=f"Number of intraday minutes per day (default {n_steps})", )
    args=parser.parse_args()
    df=load_intraday_csv(args.csv)
    X, dates=build_daily_tensor(df, n_steps=args.steps)
    save_daily_tensor(X, dates, args.out_dir, prefix="ibm")

if __name__=="__main__":
    main()