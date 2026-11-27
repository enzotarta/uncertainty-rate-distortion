"""Add Phi columns to an isolation CSV using the saved U maps, gradient maps and
the VOC labels:

  Phi_fg           U summed over the foreground
  Phi_bd           U summed over a band around the foreground edge
  Phi_fg_dl        foreground U weighted by DeepLabV3's gradient saliency
  Phi_fg_fcn       same with FCN
  p_fg_120         foreground fraction of the 120x120 map
  p_bd_120         band fraction of the 120x120 map

It then prints the within-group r and the 3-pattern ordering accuracy of each predictor.
"""

import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image
from torchvision.datasets import VOCSegmentation
from scipy.ndimage import binary_erosion, binary_dilation

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
RESULTS   = HERE.parent / "data" / "downstream_results"
RESIZE    = 480
MAP_RES   = 120              # matches the saved U/W maps

def gt_fg_mask(target_pil, res=MAP_RES):
    """Foreground (any non-bg, non-ignore) at res x res."""
    target = target_pil.resize((res, res), Image.NEAREST)
    arr = np.array(target, dtype=np.int64)
    fg = ((arr > 0) & (arr != 255)).astype(np.float32)
    return fg

def boundary_mask(fg, k=3):
    """Band around the fg edge: k dilations minus k erosions, about 2k pixels wide."""
    fg_b = fg > 0.5
    dil = binary_dilation(fg_b, iterations=k)
    ero = binary_erosion(fg_b,  iterations=k)
    return (dil & ~ero).astype(np.float32)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv_in",  type=str, default=str(RESULTS/"voc_isolation_spatial.csv"))
    ap.add_argument("--csv_out", type=str, default=str(RESULTS/"voc_isolation_spatial_aug.csv"))
    ap.add_argument("--u_npz",   type=str, default=str(RESULTS/"voc_isolation_U.npz"))
    ap.add_argument("--w_npz",   type=str, default=str(RESULTS/"voc_isolation_W.npz"))
    args = ap.parse_args()

    df = pd.read_csv(args.csv_in)
    U_data = np.load(args.u_npz)
    W_data = np.load(args.w_npz)
    print(f"Loaded {len(df)} rows, {len(U_data.files)} U-maps, {len(W_data.files)} W-maps")

    # Image set taken from the CSV
    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    indices = sorted(df.image_id.unique().tolist())
    print(f"VOC subset of {len(indices)} images, first {indices[:5]}")

    # Foreground and boundary masks at 120x120
    fg_per_img  = {}
    bd_per_img  = {}
    for idx in indices:
        _, target_pil = voc[int(idx)]
        fg = gt_fg_mask(target_pil, res=MAP_RES)
        bd = boundary_mask(fg, k=3)
        fg_per_img[int(idx)] = fg
        bd_per_img[int(idx)] = bd

    # For each (image, q, pattern, tau): Phi_fg, Phi_bd, Phi_fg_<model>
    print("Computing the Phi values")
    rows = {}
    for k in U_data.files:
        img, q, pattern, tau = k.split("__")
        img = int(img); q = int(q); tau = float(tau)
        u = U_data[k].astype(np.float32)         # (120,120)
        fg = fg_per_img[img]
        bd = bd_per_img[img]
        w_dl  = W_data[f"{img}__{q}__dl" ].astype(np.float32)
        w_fcn = W_data[f"{img}__{q}__fcn"].astype(np.float32)
        rows[(img, q, pattern, tau)] = {
            "Phi_fg":         float((u * fg).sum()),
            "Phi_bd":         float((u * bd).sum()),
            "Phi_fg_dl":      float((u * fg * w_dl).sum()),
            "Phi_fg_fcn":     float((u * fg * w_fcn).sum()),
            "p_fg_120":       float(fg.mean()),
            "p_bd_120":       float(bd.mean()),
        }

    print("Adding the columns")
    new_cols = {k: [] for k in ["Phi_fg","Phi_bd","Phi_fg_dl","Phi_fg_fcn","p_fg_120","p_bd_120"]}
    for _, r in df.iterrows():
        v = rows[(int(r.image_id), r.quality, r.pattern, round(r.tau_base, 3))]
        for k in new_cols: new_cols[k].append(v[k])
    for k in new_cols:
        df[k] = new_cols[k]

    df.to_csv(args.csv_out, index=False)
    print(f"Saved {args.csv_out}")

    # Within-group r and ordering accuracy
    from scipy import stats
    def within_corr(df, miou_col, x_col):
        rs = []
        for k, g in df.groupby(["image_id","quality","tau_base"]):
            if g[miou_col].std()==0 or g[x_col].std()==0: continue
            rs.append(stats.pearsonr(g[miou_col], g[x_col])[0])
        return np.array(rs)
    def ord_acc(df, miou_col, x_col):
        d = (df.groupby(["image_id","quality","tau_base","pattern"])
                [[miou_col, x_col]].mean().reset_index())
        c = t = 0
        for k, g in d.groupby(["image_id","quality","tau_base"]):
            if len(g)!=3: continue
            truth = g.sort_values(miou_col, ascending=False)["pattern"].tolist()
            pred  = g.sort_values(x_col,    ascending=True )["pattern"].tolist()
            c += int(truth==pred); t += 1
        return c, t

    print("\nWithin-(image,q,tau) median Pearson r")
    for mc in ["mIoU_dl","mIoU_fcn"]:
        print(f"{mc}:")
        for x in ["U_image","Phi_dl","Phi_fcn","Phi_fg","Phi_bd","Phi_fg_dl","Phi_fg_fcn"]:
            rs = within_corr(df, mc, x)
            print(f"  {x:14s}  median r={np.nanmedian(rs):+.3f}  n={len(rs)}")

    print("\n3-pattern ordering accuracy (random=0.167)")
    for mc in ["mIoU_dl","mIoU_fcn"]:
        print(f"{mc}:")
        for x in ["U_image","Phi_dl","Phi_fcn","Phi_fg","Phi_bd","Phi_fg_dl","Phi_fg_fcn"]:
            c, t = ord_acc(df, mc, x)
            print(f"  {x:14s}  {c:4d}/{t}={c/t:.3f}")

if __name__ == "__main__":
    main()
