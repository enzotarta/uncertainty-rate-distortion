"""Ordering accuracy and within-group r of Phi_fg and of scalar U for the CLIP and
BLIP runs (--task clip or blip).
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats
from torchvision.datasets import VOCSegmentation

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
RESULTS   = HERE.parent / "data" / "downstream_results"
MAP_RES   = 120


TASK_SPEC = {
    "clip": dict(
        csv      = "voc_isolation_clip_300.csv",
        u_npz    = "voc_isolation_clip_300_U.npz",
        aug_csv  = "voc_isolation_clip_300_aug.csv",
        cost_col = "cost",
        cost_lower_better = True,
        # cost = clean similarity to GT minus noisy similarity (>=0 typical)
        cost_expr = lambda df: df["sim_gt_clean"] - df["sim_gt"],
    ),
    "blip": dict(
        csv      = "voc_isolation_blip_300.csv",
        u_npz    = "voc_isolation_blip_300_U.npz",
        aug_csv  = "voc_isolation_blip_300_aug.csv",
        cost_col = "cost",
        cost_lower_better = True,
        # cost = 1 - BLEU1
        cost_expr = lambda df: 1.0 - df["BLEU1"],
    ),
}


def fg_mask_120(target_pil, ignore_label=255):
    """foreground = any non-background, non-ignore VOC class."""
    arr = np.array(target_pil.resize((MAP_RES, MAP_RES), Image.NEAREST),
                   dtype=np.int64)
    return ((arr > 0) & (arr != ignore_label)).astype(np.float32)


def within_corr(df, cost, x):
    rs = []
    for _, g in df.groupby(["image_id", "quality", "tau_base"]):
        if g[cost].std() == 0 or g[x].std() == 0: continue
        rs.append(stats.pearsonr(g[cost], g[x])[0])
    return np.array(rs)


def ord_acc(df, cost, x, cost_lower_better=True):
    """Worst pattern = highest cost (cost-lower-better convention).
    Predicted worst = highest x.  Sort both descending, compare lists."""
    d = (df.groupby(["image_id","quality","tau_base","pattern"])
            [[cost, x]].mean().reset_index())
    c = t = 0
    for _, g in d.groupby(["image_id","quality","tau_base"]):
        if len(g) != 3: continue
        truth = g.sort_values(cost, ascending=not cost_lower_better)["pattern"].tolist()
        pred  = g.sort_values(x,    ascending=False)["pattern"].tolist()
        c += int(truth == pred); t += 1
    return c, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--task", choices=["clip", "blip"], required=True)
    args = ap.parse_args()
    spec = TASK_SPEC[args.task]

    print(f"TASK = {args.task}", flush=True)
    csv_path = RESULTS / spec["csv"]
    npz_path = RESULTS / spec["u_npz"]
    aug_path = RESULTS / spec["aug_csv"]

    print(f"Loading {csv_path}", flush=True)
    df = pd.read_csv(csv_path)
    U  = np.load(npz_path)
    print(f"  {len(df)} rows, {len(U.files)} U-maps, "
          f"{df.image_id.nunique()} unique imgs", flush=True)

    df["cost"] = spec["cost_expr"](df).astype(float)

    print("Loading VOC val targets", flush=True)
    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    # 120x120 foreground masks of the needed VOC images, by image id
    needed_ids = set(int(i) for i in df.image_id.unique())
    fg_cache = {}
    for idx in sorted(needed_ids):
        _img, target = voc[idx]
        fg_cache[idx] = fg_mask_120(target)
    print(f"  built {len(fg_cache)} fg masks", flush=True)

    # Phi_fg per (img, q, pattern, tau) from U npz
    phi_fg = {}
    for k in U.files:
        img, q, pat, tau = k.split("__")
        img = int(img); q = int(q); tau = float(tau)
        if img not in fg_cache: continue
        u = U[k].astype(np.float32)
        phi_fg[(img, q, pat, round(tau, 3))] = float((u * fg_cache[img]).sum())

    out_phi = []
    for _, r in df.iterrows():
        key = (int(r.image_id), int(r.quality), r.pattern, round(r.tau_base, 3))
        out_phi.append(phi_fg.get(key, np.nan))
    df["Phi_fg"] = out_phi
    df = df.dropna(subset=["Phi_fg"]).copy()
    df.to_csv(aug_path, index=False)
    print(f"Saved {aug_path} ({len(df)} rows)", flush=True)

    print(f"\nMean cost ({args.task}) by (q, tau, pattern):")
    print(df.groupby(["quality", "tau_base", "pattern"]).cost.mean().unstack().round(4))

    print("\nWithin-(image,q,tau) median Pearson r vs cost")
    for x in ["U_image", "Phi_fg"]:
        rs = within_corr(df, "cost", x)
        print(f"  {x:10s}  median r = {np.nanmedian(rs):+.3f}  "
              f"frac r>=0.5 = {(rs>=0.5).mean():.3f}  n={len(rs)}")

    # One-sided Wilcoxon test that the Phi_fg correlation exceeds the U_image correlation,
    # paired over the groups where cost, U_image and Phi_fg all vary.
    both = df.groupby(["image_id", "quality", "tau_base"]).filter(
        lambda g: min(g["cost"].std(), g["U_image"].std(), g["Phi_fg"].std()) > 0)
    rs_u   = within_corr(both, "cost", "U_image")
    rs_phi = within_corr(both, "cost", "Phi_fg")
    if len(rs_u) > 10:
        w = stats.wilcoxon(rs_phi, rs_u, alternative="greater")
        print(f"  Wilcoxon r(Phi_fg) > r(U_image), one-sided p = {w.pvalue:.2e}")

    print("\n3-pattern ordering accuracy vs cost (random=0.167)")
    for x in ["U_image", "Phi_fg"]:
        c, t = ord_acc(df, "cost", x, cost_lower_better=spec["cost_lower_better"])
        if t == 0:
            print(f"  {x:10s}  no full triples")
        else:
            print(f"  {x:10s}  {c:4d}/{t} = {c/t:.3f}")

    # CLIP: agreement of top-1 correctness with the deterministic reconstruction
    if args.task == "clip":
        print("\nCLIP top-1 stability vs clean by pattern")
        # top1_clean and top1_correct are both 0/1 correctness flags
        df["top1_match_clean"] = (df.top1_correct == df.top1_clean).astype(int)
        print(df.groupby(["quality","tau_base","pattern"]).top1_match_clean.mean().unstack().round(3))


if __name__ == "__main__":
    main()
