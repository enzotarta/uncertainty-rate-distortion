"""SAM2 figure: segmentation swing across the three patterns by scalar-U quartile,
and ordering accuracy of Phi_fg, for DeepLabV3 / FCN on VOC and SAM2 on VOC and
Cityscapes.
"""

from pathlib import Path
import argparse
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

import plot_style
plot_style.apply()

HERE      = Path(__file__).parent
RESULTS   = HERE.parent / "data" / "downstream_results"
FIG_DIR = HERE.parent / "figures"


def within_corr(df, miou, x):
    rs = []
    for _, g in df.groupby(["image_id", "quality", "tau_base"]):
        if g[miou].std() == 0 or g[x].std() == 0: continue
        rs.append(stats.pearsonr(g[miou], g[x])[0])
    return np.array(rs)


def ord_acc(df, miou, x):
    d = (df.groupby(["image_id","quality","tau_base","pattern"])
            [[miou, x]].mean().reset_index())
    c = t = 0
    for _, g in d.groupby(["image_id","quality","tau_base"]):
        if len(g) != 3: continue
        truth = g.sort_values(miou, ascending=False)["pattern"].tolist()
        pred  = g.sort_values(x,    ascending=True )["pattern"].tolist()
        c += int(truth == pred); t += 1
    return c, t


def swing_by_U_bin(df, miou):
    df_ = df[df.U_image > 0].copy()
    df_["U_bin"] = pd.qcut(np.log10(df_.U_image), 4,
                           labels=["U1", "U2", "U3", "U4"])
    out = {}
    for ub, g in df_.groupby("U_bin", observed=False):
        means = g.groupby(["image_id","quality","tau_base","pattern"])[miou].mean()
        wide  = means.unstack()
        if wide.shape[1] < 3:
            out[ub] = np.nan; continue
        out[ub] = float((wide.max(axis=1) - wide.min(axis=1)).mean())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dlf_csv", default=str(RESULTS / "voc_isolation_spatial_300_aug.csv"))
    ap.add_argument("--sam_voc_csv", default=str(RESULTS / "voc_isolation_sam2_300_aug.csv"))
    ap.add_argument("--sam_cs_csv",  default=str(RESULTS / "cityscapes_isolation_sam2_300_aug.csv"))
    ap.add_argument("--out", default=str(FIG_DIR / "sam2_robustness.pdf"))
    args = ap.parse_args()

    dlf = pd.read_csv(args.dlf_csv)
    samv = pd.read_csv(args.sam_voc_csv)
    samc = pd.read_csv(args.sam_cs_csv)

    DL    = plot_style.ARCH["DL"]
    FCN   = plot_style.ARCH["FCN"]
    SAMV  = plot_style.PALETTE["green"]
    SAMC  = plot_style.PALETTE["orange"]

    fig = plt.figure(figsize=(11, 3.7))
    gs = fig.add_gridspec(1, 2, width_ratios=[1.2, 1.0], wspace=0.30)

    # panel A: swing by U bin
    ax = fig.add_subplot(gs[0, 0])
    bins = ["U1", "U2", "U3", "U4"]
    sw_dl   = swing_by_U_bin(dlf,  "mIoU_dl")
    sw_fcn  = swing_by_U_bin(dlf,  "mIoU_fcn")
    sw_samv = swing_by_U_bin(samv, "IoU_sam2")
    sw_samc = swing_by_U_bin(samc, "IoU_sam2")
    x = np.arange(len(bins))
    w = 0.20
    ax.bar(x - 1.5*w, [sw_dl[b]   for b in bins], w, color=DL,   edgecolor="white",
           label="DL-R101 (VOC)")
    ax.bar(x - 0.5*w, [sw_fcn[b]  for b in bins], w, color=FCN,  edgecolor="white",
           label="FCN-R50 (VOC)")
    ax.bar(x + 0.5*w, [sw_samv[b] for b in bins], w, color=SAMV, edgecolor="white",
           label="SAM2 (VOC, loose bbox)")
    ax.bar(x + 1.5*w, [sw_samc[b] for b in bins], w, color=SAMC, edgecolor="white",
           label="SAM2 (Cityscapes, tight bbox)")
    ax.set_xticks(x)
    ax.set_xticklabels(["$U_1$ (low)", "$U_2$", "$U_3$", "$U_4$ (high)"])
    ax.set_ylabel("mean within-(image, $q$, $\\tau$)\nIoU swing across patterns")
    ax.set_title("(A) Spatial-allocation swing by scalar-$U$ quartile")
    ax.legend(loc="upper left", fontsize=8.0, framealpha=0.95)

    # panel B: Phi_fg ordering accuracy
    ax = fig.add_subplot(gs[0, 1])
    accs = []
    labels = ["DL-R101\n(VOC)", "FCN-R50\n(VOC)",
              "SAM2\n(VOC, loose)", "SAM2\n(Cityscapes,\ntight)"]
    colors = [DL, FCN, SAMV, SAMC]
    for df, miou in [(dlf, "mIoU_dl"), (dlf, "mIoU_fcn"),
                     (samv, "IoU_sam2"), (samc, "IoU_sam2")]:
        c, t = ord_acc(df, miou, "Phi_fg")
        accs.append(c / t)
    bars = ax.bar(np.arange(4), accs, width=0.55, color=colors, edgecolor="white")
    for b, a in zip(bars, accs):
        ax.text(b.get_x() + b.get_width()/2, a + 0.012, f"{a:.2f}",
                ha="center", fontsize=8.5)
    ax.axhline(1/6, color="black", ls="--", lw=0.7)
    ax.text(3.4, 1/6 + 0.005, "random ($1/6$)", fontsize=8, ha="right",
            va="bottom", color="black")
    ax.set_xticks(np.arange(4))
    ax.set_xticklabels(labels, fontsize=8.5)
    ax.set_ylabel(r"$\Phi_{\mathrm{fg}}$ 3-pattern ordering accuracy")
    ax.set_title(r"(B) $\Phi_{\mathrm{fg}}$ predictor across architectures and prompt regimes")
    ax.set_ylim(0, max(accs) + 0.08)

    plt.savefig(args.out, bbox_inches="tight")
    print(f"Saved {args.out}")
    print("\n(A) swing by U bin:")
    print(pd.DataFrame({"DL": sw_dl, "FCN": sw_fcn,
                        "SAM2-VOC": sw_samv, "SAM2-CS": sw_samc}).round(3))
    print("\n(B) ordering accuracy of Phi_fg:")
    for lbl, a in zip(labels, accs):
        print(f"  {lbl.replace(chr(10), ' ')}: {a:.3f}")


if __name__ == "__main__":
    main()
