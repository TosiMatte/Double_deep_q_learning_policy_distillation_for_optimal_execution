import os
import numpy as np
import pandas as pd

def load_ibm_csv(path: str) -> pd.DataFrame:
    df=pd.read_csv(path, header=None, names=["date_raw", "time", "open", "high", "low", "close", "volume"], )
    df["datetime"]=pd.to_datetime(df["date_raw"]+" "+df["time"], format="%m/%d/%Y %H:%M", )
    df=df.sort_values("datetime").reset_index(drop=True)
    df["date"]=df["datetime"].dt.strftime("%Y-%m-%d")
    df["minute_idx"] = df.groupby("date").cumcount()
    return df

def build_raw_backtest_df(df: pd.DataFrame, instrument: str="IBM") -> pd.DataFrame:
    df = df.copy()
    df["$vwap0"]=(df["high"]+df["low"]+df["close"])/3.0
    df["$volume0"]=df["volume"]
    df["instrument"]=instrument
    df["day"]=df["date"]
    raw_df=df.set_index(["instrument", "minute_idx", "day"])[["open", "high", "low", "close", "$vwap0", "$volume0"]]
    return raw_df

def build_feature_df(df: pd.DataFrame, instrument: str = "IBM", feature_size: int = 180) -> pd.DataFrame:
    feats=[]
    idx_tuples=[]
    for date, day_df in df.groupby("date"):
        d = day_df.copy()
        row=[]
        price=d["close"].values.astype(float)
        vol=d["volume"].values.astype(float)
        p_mean=np.nanmean(price)
        p_std=np.nanstd(price) if np.nanstd(price)>0 else 1.0
        v_mean=np.nanmean(vol)
        v_std=np.nanstd(vol) if np.nanstd(vol)>0 else 1.0
        base_vec=np.array([p_mean, p_std, v_mean, v_std], dtype=np.float32)
        tiled=np.tile(base_vec, int(np.ceil(feature_size/len(base_vec))))[:feature_size]
        row=tiled
        feats.append(row)
        idx_tuples.append((instrument, date))
    feature_df=pd.DataFrame(feats, index=pd.MultiIndex.from_tuples(idx_tuples, names=["instrument", "date"]), columns=[f"f{i}" for i in range(feature_size)], )
    return feature_df

def main():
    root=os.path.dirname(os.path.abspath(__file__))
    data_root=os.path.join(root, "data")
    raw_txt=os.path.join(data_root, "raw", "IBM.txt")
    raw_out=os.path.join(data_root, "processed", "IBM.pkl.backtest")
    feat_out=os.path.join(data_root, "processed", "IBM.pkl")
    print(f"Loading CSV from: {raw_txt}")
    df=load_ibm_csv(raw_txt)
    print("Building raw backtest dataframe...")
    raw_df=build_raw_backtest_df(df, instrument="IBM")
    os.makedirs(os.path.dirname(raw_out), exist_ok=True)
    raw_df.to_pickle(raw_out)
    print(f"Saved raw backtest to: {raw_out}")
    print(raw_df.head())
    print("Building feature dataframe...")
    feature_df=build_feature_df(df, instrument="IBM", feature_size=180)
    os.makedirs(os.path.dirname(feat_out), exist_ok=True)
    feature_df.to_pickle(feat_out)
    print(f"Saved feature dataframe to: {feat_out}")
    print(feature_df.head())
    print("Done.")

if __name__ == "__main__":
    main()