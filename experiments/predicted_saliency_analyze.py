"""Replace the GT mask in Phi_fg with a predicted saliency map (--provider rembg, sam2, or
centroid: a Gaussian centred on the image) and recompute the ordering accuracy and the
within-group r on the 300-image VOC run. Maps are cached at 120 x 120.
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

MAP_RES = 120
RESIZE  = 480



def saliency_rembg(img_pil):
    from rembg import new_session, remove
    if not hasattr(saliency_rembg, "_sess"):
        saliency_rembg._sess = new_session(model_name="u2net")
    out = remove(img_pil, only_mask=True, session=saliency_rembg._sess,
                 post_process_mask=False)
    arr = np.array(out, dtype=np.float32) / 255.0
    return arr   # native size


def saliency_sam2_grid(img_pil, n=3):
    """Grid of n*n point prompts; union of resulting masks."""
    import torch
    from transformers import Sam2Model, Sam2Processor
    if not hasattr(saliency_sam2_grid, "_m"):
        saliency_sam2_grid._proc = Sam2Processor.from_pretrained(
            "facebook/sam2.1-hiera-tiny")
        saliency_sam2_grid._m = Sam2Model.from_pretrained(
            "facebook/sam2.1-hiera-tiny").to("cuda:0").eval()
    proc, model = saliency_sam2_grid._proc, saliency_sam2_grid._m
    W, H = img_pil.size
    xs = np.linspace(W * 0.15, W * 0.85, n)
    ys = np.linspace(H * 0.15, H * 0.85, n)
    union = np.zeros((H, W), dtype=bool)
    for x in xs:
        for y in ys:
            inp = proc(images=img_pil,
                       input_points=[[[[float(x), float(y)]]]],
                       input_labels=[[[1]]],
                       return_tensors="pt").to("cuda:0")
            with torch.no_grad():
                out = model(**inp, multimask_output=False)
            masks = proc.post_process_masks(
                out.pred_masks.cpu(), inp["original_sizes"].cpu().tolist())
            m = masks[0][0, 0].numpy().astype(bool)
            union |= m
    return union.astype(np.float32)


def saliency_centroid(img_pil):
    W, H = img_pil.size
    yy, xx = np.mgrid[0:H, 0:W]
    cx, cy = W / 2, H / 2
    sx, sy = W * 0.25, H * 0.25
    return np.exp(-((xx - cx) ** 2 / (2 * sx**2)
                    + (yy - cy) ** 2 / (2 * sy**2))).astype(np.float32)


PROVIDERS = {
    "rembg": saliency_rembg,
    "sam2":  saliency_sam2_grid,
    "centroid": saliency_centroid,
}



def downsample_120(arr):
    img = Image.fromarray((arr * 255).clip(0, 255).astype(np.uint8))
    img = img.resize((MAP_RES, MAP_RES), Image.BILINEAR)
    return (np.array(img, dtype=np.float32) / 255.0)


def voc_gt_fg(voc, image_id):
    _, t = voc[int(image_id)]
    arr = np.array(t.resize((MAP_RES, MAP_RES), Image.NEAREST), dtype=np.int64)
    return ((arr > 0) & (arr != 255)).astype(np.float32)


def within_corr(df, x):
    rs = []
    for _, g in df.groupby(["image_id", "quality", "tau_base"]):
        if g.mIoU_dl.std() == 0 or g[x].std() == 0: continue
        rs.append(stats.pearsonr(g.mIoU_dl, g[x])[0])
    return np.array(rs)


def ord_acc(df, miou, x):
    d = (df.groupby(["image_id", "quality", "tau_base", "pattern"])
            [[miou, x]].mean().reset_index())
    c = t = 0
    for _, g in d.groupby(["image_id", "quality", "tau_base"]):
        if len(g) != 3: continue
        truth = g.sort_values(miou, ascending=False)["pattern"].tolist()
        pred  = g.sort_values(x,    ascending=True )["pattern"].tolist()
        c += int(truth == pred); t += 1
    return c, t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=list(PROVIDERS.keys()),
                    default="rembg")
    ap.add_argument("--csv", default=str(RESULTS / "voc_isolation_spatial_300_aug.csv"))
    ap.add_argument("--u_npz", default=str(RESULTS / "voc_isolation_U_300.npz"))
    ap.add_argument("--out_npz", default=None,
                    help="Where to cache predicted saliency maps")
    ap.add_argument("--limit", type=int, default=None,
                    help="For smoke testing; uses first N images only.")
    args = ap.parse_args()
    if args.out_npz is None:
        args.out_npz = str(RESULTS / f"voc_saliency_{args.provider}_300.npz")

    df = pd.read_csv(args.csv)
    U  = np.load(args.u_npz)
    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)

    cache_path = Path(args.out_npz)
    if cache_path.exists():
        print(f"Reusing cached saliency: {cache_path}")
        sal_data = np.load(cache_path)
        sal_cache = {int(k): sal_data[k] for k in sal_data.files}
    else:
        print(f"Computing {args.provider} saliency on "
              f"{len(df.image_id.unique())} images")
        provider = PROVIDERS[args.provider]
        sal_cache = {}
        ids = sorted(df.image_id.unique())
        if args.limit: ids = ids[:args.limit]
        for i, img_id in enumerate(ids):
            img_pil, _ = voc[int(img_id)]
            img_pil = img_pil.convert("RGB").resize((RESIZE, RESIZE),
                                                    Image.BILINEAR)
            sal = provider(img_pil)
            sal_cache[int(img_id)] = downsample_120(sal).astype(np.float16)
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(ids)}", flush=True)
        np.savez_compressed(cache_path, **{str(k): v for k, v in sal_cache.items()})
        print(f"Saved {cache_path}")

    # GT and predicted Phi for every (image, q, pattern, tau)
    gt_cache = {int(i): voc_gt_fg(voc, i) for i in df.image_id.unique()}
    rows = {}
    for k in U.files:
        img, q, pat, tau = k.split("__")
        img = int(img); q = int(q); tau = float(tau)
        if img not in sal_cache: continue
        u = U[k].astype(np.float32)
        gt = gt_cache[img]
        sal = sal_cache[img].astype(np.float32)
        rows[(img, q, pat, round(tau, 3))] = {
            "Phi_fg":   float((u * gt).sum()),
            "Phi_pred": float((u * sal).sum()),
            "iou_pred_gt": float(((sal > 0.5) & (gt > 0.5)).sum() /
                                  max(((sal > 0.5) | (gt > 0.5)).sum(), 1)),
        }

    cols = {k: [] for k in ["Phi_fg_chk", "Phi_pred", "iou_pred_gt"]}
    keep = []
    for _, r in df.iterrows():
        key = (int(r.image_id), r.quality, r.pattern, round(r.tau_base, 3))
        if key in rows:
            keep.append(True)
            cols["Phi_fg_chk"].append(rows[key]["Phi_fg"])
            cols["Phi_pred"].append(rows[key]["Phi_pred"])
            cols["iou_pred_gt"].append(rows[key]["iou_pred_gt"])
        else:
            keep.append(False)
            for k in cols: cols[k].append(np.nan)
    df["Phi_pred"] = cols["Phi_pred"]
    df["iou_pred_gt"] = cols["iou_pred_gt"]
    df = df[pd.Series(keep)].copy()

    print(f"\nSaliency vs GT mean IoU (per image): {df.iou_pred_gt.mean():.3f}")
    print(f"Phi_pred / Phi_fg correlation across rows: "
          f"{df[['Phi_pred','Phi_fg']].corr().iloc[0,1]:.3f}")

    print("\nWithin-(image,q,tau) median Pearson r vs mIoU_dl")
    for x in ["U_image", "Phi_fg", "Phi_pred"]:
        rs = within_corr(df, x)
        print(f"  {x:10s}  median r = {np.nanmedian(rs):+.3f}  n={len(rs)}")

    print("\n3-pattern ordering accuracy vs mIoU_dl (random=0.167)")
    for x in ["U_image", "Phi_fg", "Phi_pred"]:
        c, t = ord_acc(df, "mIoU_dl", x)
        print(f"  {x:10s}  {c:4d}/{t} = {c/t:.3f}")

    print("\n3-pattern ordering accuracy vs mIoU_fcn (random=0.167)")
    for x in ["U_image", "Phi_fg", "Phi_pred"]:
        c, t = ord_acc(df, "mIoU_fcn", x)
        print(f"  {x:10s}  {c:4d}/{t} = {c/t:.3f}")


if __name__ == "__main__":
    main()
