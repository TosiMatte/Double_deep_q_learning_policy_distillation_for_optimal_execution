import os
import numpy as np
import pandas as pd

base_dir=os.path.dirname(os.path.abspath(__file__))
data_root=os.path.join(base_dir, "..", "data")
raw_dir=os.path.join(data_root, "raw")
orders_root=os.path.join(data_root, "orders")
ibm_file=os.path.abspath("./data/raw/IBM.txt")
train_path=os.path.abspath("./data/orders/train")
valid_path=os.path.abspath("./data/orders/valid")
test_path=os.path.abspath("./data/orders/test")
all_path=os.path.abspath("./data/orders/all")
for p in [train_path, valid_path, test_path, all_path]:
    if not os.path.exists(p):
        os.makedirs(p)

def load_ibm_minute_data(path: str) -> pd.DataFrame:
    df=pd.read_csv(path, header=None, names=["date_raw", "time", "open", "high", "low", "close", "volume"], )
    df["datetime"]=pd.to_datetime(df["date_raw"]+" "+df["time"], format="%m/%d/%Y %H:%M", )
    df["date"]=df["datetime"].dt.strftime("%Y-%m-%d")
    df=df.sort_values("datetime").reset_index(drop=True)
    df=df[["date", "time", "datetime", "open", "high", "low", "close", "volume"]]
    return df

def generate_order_from_ibm(df: pd.DataFrame, start: int, end: int) -> pd.DataFrame:
    df=df.copy()
    df["bar_index"]=df.groupby("date").cumcount()
    df=df[(df["bar_index"] >= start) & (df["bar_index"] < end)]
    if df.empty:
        return pd.DataFrame()
    df["$volume0"]=df["volume"]
    df["$vwap0"]=(df["high"]+df["low"]+df["close"])/3.0
    order=df.groupby(["date", "time"])[["$volume0", "$vwap0"]].mean().dropna()
    log_mu=-3.28
    log_sigma=1.14
    mult=np.random.lognormal(log_mu, log_sigma, size=len(order))
    order["amount"]=mult*order["$volume0"]
    order["order_type"]=0
    order=order.drop(columns=["$volume0", "$vwap0"])
    return order

def split_and_save_orders(order: pd.DataFrame, symbol_name: str = "IBM") -> None:
    if order.empty:
        print("No orders generated; nothing to save.")
        return
    date_index=order.index.get_level_values(0)
    order_train=order[date_index < "2018-01-01"]
    order_valid=order[(date_index >= "2018-01-01") & (date_index < "2020-01-01")]
    order_test=order[date_index >= "2020-01-01"]
    fname=f"{symbol_name}.pkl.target"
    if len(order_train)>0:
        order_train.to_pickle(os.path.join(train_path, fname))
    if len(order_valid)>0:
        order_valid.to_pickle(os.path.join(valid_path, fname))
    if len(order_test)>0:
        order_test.to_pickle(os.path.join(test_path, fname))
    if len(order)>0:
        order.to_pickle(os.path.join(all_path, fname))
    print(f"Saved orders for {symbol_name}: " f"train={len(order_train)}, valid={len(order_valid)}, " f"test={len(order_test)}, all={len(order)}")

if __name__ == "__main__":
    print(f"Loading IBM minute data from {ibm_file} ...")
    df_ibm=load_ibm_minute_data(ibm_file)
    start=0
    end=239
    counts=df_ibm.groupby("date").size()
    valid_dates=counts[counts>=end].index
    print(f"Total dates: {len(counts)}, valid full days: {len(valid_dates)}")
    df_ibm=df_ibm[df_ibm["date"].isin(valid_dates)]
    print("After filtering, dates range:", df_ibm["date"].min(), "→", df_ibm["date"].max())
    print("Generating orders ...")
    order_ibm=generate_order_from_ibm(df_ibm, start=start, end=end)
    print("Splitting and saving orders ...")
    split_and_save_orders(order_ibm, symbol_name="IBM")
    print("Done")
