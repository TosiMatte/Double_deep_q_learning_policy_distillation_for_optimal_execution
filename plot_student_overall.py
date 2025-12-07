import json
import os
import numpy as np
import matplotlib.pyplot as plt

root=r"C:/Users/tosim/Desktop/Magistrale/Tesi magistrale/Final/data/log"
teacher_res=os.path.join(root, "Eval", "student", "res.json")
out_prefix=os.path.join(root, "Eval", "student", "fig_student_overall")

def load_res(path):
    with open(path, "r") as f:
        return json.load(f)

def safe_mean_std(x):
    x=np.array(x, dtype=float)
    if x.size==0:
        return np.nan, np.nan
    if x.size==1:
        return float(x[0]), 0.0
    return float(x.mean()), float(x.std(ddof=1))

def main():
    if not os.path.exists(teacher_res):
        print("res.json not found at:", teacher_res)
        return
    data=load_res(teacher_res)
    rews=np.array(data.get("rews", []), dtype=float)
    ffr=np.array(data.get("ffr", []), dtype=float)
    pa=np.array(data.get("PA", []), dtype=float)
    rew_mean, rew_std=safe_mean_std(rews)
    ffr_mean, ffr_std=safe_mean_std(ffr)
    pa_mean, pa_std=safe_mean_std(pa)
    print("=== Student overall stats ===")
    print(f"Reward: mean={rew_mean:.4f}, std={rew_std:.4f}")
    if not np.isnan(ffr_mean):
        print(f"FFR: mean={ffr_mean:.2f} %, std={ffr_std:.2f} %")
    if not np.isnan(pa_mean):
        print(f"PA: mean={pa_mean:.2f} bps, std={pa_std:.2f} bps")
    labels=[]
    means=[]
    stds=[]
    labels.append("Reward")
    means.append(rew_mean)
    stds.append(rew_std)
    if not np.isnan(ffr_mean):
        labels.append("FFR (%)")
        means.append(ffr_mean)
        stds.append(ffr_std)
    if not np.isnan(pa_mean):
        labels.append("PA (bps)")
        means.append(pa_mean)
        stds.append(pa_std)
    x=np.arange(len(labels))
    width=0.6
    plt.figure(figsize=(6, 4))
    plt.bar(x, means, yerr=stds, width=width, capsize=4)
    plt.xticks(x, labels, rotation=15)
    plt.title("Student – Overall Metrics")
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_prefix+"_summary.png", dpi=200)
    print("Saved:", out_prefix+"_summary.png")
    plt.figure(figsize=(6, 4))
    plt.hist(rews, bins=10)
    plt.xlabel("Episode reward")
    plt.ylabel("Count")
    plt.title("Student – Distribution of Episode Rewards")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(out_prefix+"_reward_hist.png", dpi=200)
    print("Saved:", out_prefix+"_reward_hist.png")
    if pa.size>0 and not np.all(pa==0):
        plt.figure(figsize=(6, 4))
        plt.hist(pa, bins=10)
        plt.xlabel("Price Advantage (bps)")
        plt.ylabel("Count")
        plt.title("Student – Distribution of Price Advantage vs TWAP")
        plt.axvline(0.0, linestyle="--", linewidth=1, label="TWAP baseline (0 bps)")
        plt.legend()
        plt.grid(alpha=0.3)
        plt.tight_layout()
        plt.savefig(out_prefix + "_pa_hist.png", dpi=200)
        print("Saved:", out_prefix + "_pa_hist.png")
if __name__=="__main__":
    main()