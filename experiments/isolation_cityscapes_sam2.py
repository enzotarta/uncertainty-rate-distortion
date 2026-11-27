"""Cityscapes val version of isolation_voc_spatial_sam2.py. The target is the largest instance in
gtFine_instanceIds (id = class * 1000 + instance) with at least 400 pixels and a box of at least
8 pixels per side, given to SAM2 as a box prompt. Images are resized to 512 x 1024; U maps are
stored at 120 x 120, as in the VOC runs.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from compressai.zoo import bmshj2018_factorized
from transformers import Sam2Model, Sam2Processor
import lpips

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "cityscapes"
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITIES   = [2, 4, 6]
TAU_TARGETS = [0.4, 0.8, 1.6]
N_SAMPLES   = 10
N_IMAGES    = 300
MAP_RES     = 120
IMG_H, IMG_W = 512, 1024

SAM2_CKPT   = "facebook/sam2.1-hiera-tiny"
DEVICE      = torch.device("cuda:0")


def list_cs_val_images(root):
    """List of (image_id, image_path, instance_path), one per val image."""
    img_root = root / "leftImg8bit" / "val"
    gt_root  = root / "gtFine"      / "val"
    items = []
    for city_dir in sorted(img_root.iterdir()):
        for img_file in sorted(city_dir.glob("*_leftImg8bit.png")):
            base = img_file.name.replace("_leftImg8bit.png", "")
            inst = gt_root / city_dir.name / f"{base}_gtFine_instanceIds.png"
            items.append((base, img_file, inst))
    return items


def pick_largest_instance(instance_pil, target_hw, min_pix=400):
    """Resize instance map (NEAREST), return (binary mask [H,W] bool,
    bbox [x1,y1,x2,y2] floats, instance_class int) or None."""
    H, W = target_hw
    inst = instance_pil.resize((W, H), Image.NEAREST)
    arr = np.array(inst, dtype=np.int64)
    # instance pixels have ids >= 1000 (encoding: class_id*1000 + inst_id)
    valid = arr >= 1000
    if not valid.any():
        return None
    ids, counts = np.unique(arr[valid], return_counts=True)
    order = np.argsort(-counts)
    for k in order:
        iid = int(ids[k])
        n = int(counts[k])
        if n < min_pix:
            return None
        mask = (arr == iid)
        ys, xs = np.where(mask)
        bbox = [float(xs.min()), float(ys.min()),
                float(xs.max()), float(ys.max())]
        # need a non-degenerate bbox
        if (bbox[2] - bbox[0]) < 8 or (bbox[3] - bbox[1]) < 8:
            continue
        return mask, bbox, iid // 1000
    return None


def fg_latent_mask_from_pix(fg_pix_bool, latent_hw):
    """Downsample a numpy [H, W] bool mask to a torch [h, w] float mask on the CPU."""
    H, W = fg_pix_bool.shape
    h, w = latent_hw
    fg_pix = torch.from_numpy(fg_pix_bool.astype(np.float32))
    fg_pix = fg_pix.unsqueeze(0).unsqueeze(0)
    fg_lat = F.interpolate(fg_pix, size=(h, w), mode="bilinear",
                           align_corners=False)[0, 0]
    return (fg_lat > 0.5).float()


def make_pattern(yq, mask, tau_base, pattern, rng):
    n = rng.normal(size=yq.shape).astype(np.float32)
    noise = torch.from_numpy(n).to(yq.device)
    if pattern == "uniform":
        return noise * tau_base
    if pattern == "fg_only":
        p = float(mask.mean().item())
        if p < 1e-3:
            return noise * tau_base
        return noise * (tau_base / np.sqrt(p)) * mask.unsqueeze(0).unsqueeze(0)
    if pattern == "bg_only":
        bg = 1.0 - mask
        p = float(bg.mean().item())
        if p < 1e-3:
            return noise * tau_base
        return noise * (tau_base / np.sqrt(p)) * bg.unsqueeze(0).unsqueeze(0)
    raise ValueError(pattern)


def downsample_map(m, res=MAP_RES):
    out = F.interpolate(m.unsqueeze(0).unsqueeze(0).float(),
                        size=(res, res), mode="bilinear",
                        align_corners=False)[0, 0]
    return out.detach().cpu().numpy().astype(np.float16)


def tensor_to_pil(x):
    arr = (x.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def sam2_iou(sam2, sam2_proc, pil_img, bbox, gt_mask):
    inp = sam2_proc(images=pil_img, input_boxes=[[bbox]],
                    return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = sam2(**inp, multimask_output=False)
    masks = sam2_proc.post_process_masks(
        out.pred_masks.cpu(), inp["original_sizes"].cpu().tolist())
    m = masks[0][0, 0].numpy().astype(bool)
    inter = float(np.logical_and(m, gt_mask).sum())
    union = float(np.logical_or(m, gt_mask).sum())
    iou = inter / union if union > 0 else float("nan")
    return iou, float(out.iou_scores.cpu().numpy().flatten()[0])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    ap.add_argument("--qualities", type=int, nargs="+", default=QUALITIES)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_TARGETS)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "cityscapes_isolation_sam2.csv"))
    ap.add_argument("--out_u_npz", type=str,
                    default=str(OUT_DIR / "cityscapes_isolation_sam2_U.npz"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_images, args.tau, args.n_samples, args.qualities = 4, [0.4, 1.6], 4, [4]

    print(f"Device {DEVICE}, qualities {args.qualities}, tau {args.tau}, "
          f"n_samples {args.n_samples}, n_images {args.n_images}", flush=True)

    items = list_cs_val_images(DATA_ROOT)
    print(f"Cityscapes val: {len(items)} images", flush=True)
    rng_idx = np.random.default_rng(0)
    keep = rng_idx.choice(len(items), size=min(args.n_images, len(items)),
                          replace=False)
    keep.sort()
    items = [items[i] for i in keep]
    print(f"Selected {len(items)} images, first {[it[0] for it in items[:3]]}",
          flush=True)

    print(f"Loading SAM2 ({SAM2_CKPT})", flush=True)
    sam2_proc = Sam2Processor.from_pretrained(SAM2_CKPT)
    sam2 = Sam2Model.from_pretrained(SAM2_CKPT).to(DEVICE).eval()
    for p in sam2.parameters():
        p.requires_grad_(False)

    print("Loading LPIPS-VGG", flush=True)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["image_id", "quality", "bpp", "pattern", "tau_base",
                  "sample_idx", "U_image", "D", "P",
                  "IoU_sam2", "IoU_score_sam2",
                  "p_fg", "iou_clean", "instance_class", "instance_pix"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    rng_noise = np.random.default_rng(1)
    U_npz = {}
    skipped = 0

    for q in args.qualities:
        print(f"\nquality {q}", flush=True)
        codec = bmshj2018_factorized(quality=q, pretrained=True).to(DEVICE).eval()

        for i_img, (img_id, img_path, inst_path) in enumerate(items):
            img_pil = Image.open(img_path).convert("RGB").resize(
                (IMG_W, IMG_H), Image.BILINEAR)
            inst_pil = Image.open(inst_path)
            picked = pick_largest_instance(inst_pil, (IMG_H, IMG_W))
            if picked is None:
                skipped += 1
                continue
            gt_mask, bbox, inst_class = picked
            instance_pix = int(gt_mask.sum())

            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                y  = codec.g_a(x)
                yq = torch.round(y)
            H, W = yq.shape[-2:]
            fg_mask_lat = fg_latent_mask_from_pix(gt_mask, (H, W)).to(DEVICE)
            p_fg = float(fg_mask_lat.mean().item())

            n_pix = x.shape[-2] * x.shape[-1]
            with torch.no_grad():
                bits_str = codec.compress(x)
            bits = sum(len(s[0]) * 8 for s in bits_str["strings"])
            bpp = bits / n_pix

            with torch.no_grad():
                x_det = torch.clamp(codec.g_s(yq), 0, 1)
            iou_clean, _ = sam2_iou(sam2, sam2_proc,
                                    tensor_to_pil(x_det[0]), bbox, gt_mask)

            for tau_base in args.tau:
                for pattern in ["uniform", "fg_only", "bg_only"]:
                    samples = []
                    with torch.no_grad():
                        for _ in range(args.n_samples):
                            noise = make_pattern(yq, fg_mask_lat, tau_base,
                                                 pattern, rng_noise)
                            xhat = torch.clamp(codec.g_s(yq + noise), 0, 1)
                            samples.append(xhat)
                        samples = torch.cat(samples, dim=0)

                    U_field = samples.var(dim=0, unbiased=False).mean(dim=0)
                    U_image = float(U_field.mean().item())
                    U_npz[f"{img_id}__{q}__{pattern}__{tau_base:.3f}"] = \
                        downsample_map(U_field)

                    for k in range(samples.shape[0]):
                        xhat = samples[k:k+1]
                        with torch.no_grad():
                            D = ((x - xhat) ** 2).mean().item()
                            P = lpips_fn(2*x - 1, 2*xhat - 1).item()
                        iou, iou_score = sam2_iou(
                            sam2, sam2_proc, tensor_to_pil(xhat[0]),
                            bbox, gt_mask)
                        writer.writerow(dict(
                            image_id=img_id, quality=q,
                            bpp=float(bpp), pattern=pattern,
                            tau_base=float(tau_base),
                            sample_idx=int(k),
                            U_image=float(U_image),
                            D=float(D), P=float(P),
                            IoU_sam2=float(iou),
                            IoU_score_sam2=float(iou_score),
                            p_fg=p_fg,
                            iou_clean=float(iou_clean),
                            instance_class=int(inst_class),
                            instance_pix=instance_pix,
                        ))
                    csv_file.flush()

            if (i_img + 1) % 5 == 0 or i_img == 0:
                print(f"  q={q}  img {i_img+1}/{len(items)}  "
                      f"bpp={bpp:.3f}  p_fg={p_fg:.3f}  "
                      f"iou_clean={iou_clean:.3f}  cls={inst_class}",
                      flush=True)

        del codec
        torch.cuda.empty_cache()

    csv_file.close()
    np.savez_compressed(args.out_u_npz, **U_npz)
    print(f"\nSaved {args.out_csv}")
    print(f"Saved {args.out_u_npz}  ({len(U_npz)} maps)")
    print(f"Skipped {skipped} (image, quality) pairs with no usable instance")


if __name__ == "__main__":
    main()
