import json
import os
import numpy as np
import matplotlib.pyplot as plt

root=r"C:/Users/tosim/Desktop/Magistrale/Tesi magistrale/Final/data/log"
teacher_res=os.path.join(root, "Eval", "teacher", "res.json")
OUT_PLOT=os.path.join(root, "Eval", "teacher", "fig_teacher_vs_twap.png")

def load_res(path):
    with open(path, "r") as f:
        return json.load(f)

def main():
    if not os.path.exists(teacher_res):
        print("res.json not found at:", teacher_res)
        return
    data=load_res(teacher_res)
    pa=np.array(data.get("PA", []), dtype=float)
    mask=(~np.isnan(pa))
    pa=pa[mask]
    if pa.size==0:
        print("No PA data found.")
        return
    mean_pa=float(pa.mean())
    std_pa=float(pa.std(ddof=1)) if pa.size>1 else 0.0
    win_rate=float((pa>0).mean())*100.0
    print("=== Teacher vs TWAP ===")
    print(f"Mean PA: {mean_pa:.2f} bps")
    print(f"Std PA : {std_pa:.2f} bps")
    print(f"Fraction of episodes beating TWAP (PA>0): {win_rate:.2f}%")
    plt.figure(figsize=(5, 4))
    plt.bar([0], [mean_pa], yerr=[std_pa], width=0.5, capsize=4, label="Teacher")
    plt.axhline(0.0, linestyle="--", linewidth=1, color="black", label="TWAP baseline")
    plt.xticks([0], ["Teacher"])
    plt.ylabel("Price Advantage (bps)")
    plt.title("Teacher vs TWAP (Average Price Advantage)")
    plt.legend()
    plt.grid(axis="y", alpha=0.3)
    plt.tight_layout()
    plt.savefig(OUT_PLOT, dpi=200)
    print("Saved:", OUT_PLOT)
if __name__ == "__main__":
    main()