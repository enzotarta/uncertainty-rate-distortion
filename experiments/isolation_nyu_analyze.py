"""Ordering accuracy and within-group correlations of U_image and Phi_fg for the NYU
depth run; also writes the CSV with a Phi_fg column.
AbsRel is an error, so patterns are ranked from worst to best.
"""

import argparse
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats

HERE      = Path(__file__).parent
NYU_PATH  = HERE.parent / "data" / "nyu" / "nyu_depth_v2_labeled.mat"
RESULTS   = HERE.parent / "data" / "downstream_results"
MAP_RES   = 120


def fg_mask_120(depth_full, ignore_thresh=(0.1, 10.0)):
    """Foreground mask: valid pixels nearer than the per-image median depth."""
    img = Image.fromarray(depth_full.astype(np.float32)).resize(
        (MAP_RES, MAP_RES), Image.NEAREST)
    d = np.array(img, dtype=np.float32)
    valid = (d > ignore_thresh[0]) & (d < ignore_thresh[1])
    if valid.sum() < 50:
        return None
    med = float(np.median(d[valid]))
    return ((d < med) & valid).astype(np.float32)


def within_corr(df, miou, x):
    rs = []
    for _, g in df.groupby(["image_id", "quality", "tau_base"]):
        if g[miou].std() == 0 or g[x].std() == 0: continue
        rs.append(stats.pearsonr(g[miou], g[x])[0])
    return np.array(rs)


def ord_acc(df, miou, x, miou_lower_is_better=True):
    """Ordering accuracy when the metric is an error (AbsRel): rank both by descending value."""
    d = (df.groupby(["image_id","quality","tau_base","pattern"])
            [[miou, x]].mean().reset_index())
    c = t = 0
    for _, g in d.groupby(["image_id","quality","tau_base"]):
        if len(g) != 3: continue
        truth = g.sort_values(miou,
                              ascending=not miou_lower_is_better)["pattern"].tolist()
        # A larger Phi_fg should mean a larger AbsRel, so both are sorted in descending order.
        pred  = g.sort_values(x, ascending=False)["pattern"].tolist()
        c += int(truth == pred); t += 1
    return c, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", default=str(RESULTS / "nyu_isolation_dpt_300.csv"))
    ap.add_argument("--u_npz", default=str(RESULTS / "nyu_isolation_dpt_300_U.npz"))
    ap.add_argument("--aug_csv", default=str(RESULTS / "nyu_isolation_dpt_300_aug.csv"))
    args = ap.parse_args()

    print(f"Loading {args.csv}", flush=True)
    df = pd.read_csv(args.csv)
    U  = np.load(args.u_npz)
    print(f"  {len(df)} rows, {len(U.files)} U-maps", flush=True)
    print(f"  unique imgs: {df.image_id.nunique()}")

    # Per-image fg mask (near-camera half)
    f = h5py.File(NYU_PATH, "r")
    print("  building fg masks", flush=True)
    fg_cache = {}
    for img_id in df.image_id.unique():
        depth_np = np.transpose(f["depths"][int(img_id)], (1, 0))
        m = fg_mask_120(depth_np)
        if m is not None:
            fg_cache[int(img_id)] = m
    print(f"  built {len(fg_cache)} fg masks")

    # Phi_fg per (img, q, pattern, tau)
    phi_fg = {}
    for k in U.files:
        img, q, pat, tau = k.split("__")
        img = int(img); q = int(q); tau = float(tau)
        if img not in fg_cache: continue
        u = U[k].astype(np.float32)
        phi_fg[(img, q, pat, round(tau, 3))] = float((u * fg_cache[img]).sum())

    out = []
    for _, r in df.iterrows():
        key = (int(r.image_id), r.quality, r.pattern, round(r.tau_base, 3))
        out.append(phi_fg.get(key, np.nan))
    df["Phi_fg"] = out
    df = df.dropna(subset=["Phi_fg"]).copy()
    df.to_csv(args.aug_csv, index=False)
    print(f"Saved {args.aug_csv} ({len(df)} rows)")

    print("\nMean AbsRel by (q, tau, pattern):")
    print(df.groupby(["quality", "tau_base", "pattern"]).AbsRel.mean().unstack().round(3))

    print("\nWithin-(image,q,tau) median Pearson r vs AbsRel")
    for x in ["U_image", "Phi_fg"]:
        rs = within_corr(df, "AbsRel", x)
        print(f"  {x:10s}  median r = {np.nanmedian(rs):+.3f}  n={len(rs)}")

    print("\n3-pattern ordering accuracy vs AbsRel (random=0.167)")
    for x in ["U_image", "Phi_fg"]:
        c, t = ord_acc(df, "AbsRel", x, miou_lower_is_better=True)
        print(f"  {x:10s}  {c:4d}/{t} = {c/t:.3f}")


if __name__ == "__main__":
    main()
