"""Isolation experiment on NYU Depth v2 with Depth-Anything-V2-Small, scored with
AbsRel and log-RMSE. The foreground is the nearer half of the valid pixels (depth below the
image median).
"""

import argparse
import csv
from pathlib import Path

import h5py
import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image

from compressai.zoo import bmshj2018_factorized
from transformers import AutoModelForDepthEstimation, AutoImageProcessor
import lpips

HERE      = Path(__file__).parent
NYU_PATH  = HERE.parent / "data" / "nyu" / "nyu_depth_v2_labeled.mat"
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITIES   = [2, 4, 6]
TAU_TARGETS = [0.4, 0.8, 1.6]
N_SAMPLES   = 10
N_IMAGES    = 300
MAP_RES     = 120
IMG_SIZE    = 480

DPT_CKPT    = "depth-anything/Depth-Anything-V2-Small-hf"
DEVICE      = torch.device("cuda:0")


def load_nyu_indices(n_images, seed=0):
    """Picks n_images deterministically from the 1449 images of the NYU Depth v2 labelled set."""
    rng = np.random.default_rng(seed)
    indices = rng.choice(1449, size=min(n_images, 1449), replace=False)
    indices.sort()
    return indices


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


def fg_latent_mask(sal_pix_bool, latent_hw):
    H, W = sal_pix_bool.shape
    h, w = latent_hw
    sal = torch.from_numpy(sal_pix_bool.astype(np.float32))
    sal = sal.unsqueeze(0).unsqueeze(0)
    out = F.interpolate(sal, size=(h, w), mode="bilinear",
                        align_corners=False)[0, 0]
    return (out > 0.5).float()


def tensor_to_pil(x):
    arr = (x.clamp(0, 1) * 255).byte().permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(arr)


def absrel_logRMSE(d_pred_disp, d_gt, valid):
    """Scale- and shift-invariant relative depth error (MiDaS / DPT convention).
    d_pred_disp: predicted disparity from Depth-Anything-V2;
    d_gt: GT depth in metres; valid: bool mask.
    Fits a * d_pred_disp + b to the target disparity 1 / d_gt by least squares,
    then reports AbsRel and log-RMSE."""
    d_pred_disp = np.asarray(d_pred_disp, dtype=np.float64)
    d_gt        = np.asarray(d_gt,        dtype=np.float64)
    if valid.sum() < 100:
        return float("nan"), float("nan")
    p = d_pred_disp[valid]
    g = d_gt[valid]
    t = 1.0 / np.maximum(g, 1e-3)             # target disparity
    A = np.stack([p, np.ones_like(p)], axis=1)
    coef, *_ = np.linalg.lstsq(A, t, rcond=None)
    a, b = float(coef[0]), float(coef[1])
    p_aligned_disp = a * p + b
    p_aligned_disp = np.maximum(p_aligned_disp, 1e-3)
    p_aligned_depth = 1.0 / p_aligned_disp
    abs_rel = float(np.mean(np.abs(p_aligned_depth - g) / np.maximum(g, 1e-3)))
    log_rmse = float(np.sqrt(np.mean(
        (np.log(np.maximum(p_aligned_depth, 1e-3)) - np.log(np.maximum(g, 1e-3))) ** 2)))
    return abs_rel, log_rmse


def run_dpt(dpt, dpt_proc, pil_img):
    """Relative disparity predicted by Depth-Anything-V2 (larger is nearer) at the
    original PIL resolution, as np.float32."""
    inp = dpt_proc(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        out = dpt(**inp)
    pred = out.predicted_depth.squeeze().cpu().numpy().astype(np.float32)
    # The model predicts at the processor's working resolution; resize bilinearly to the PIL size.
    if pred.shape != pil_img.size[::-1]:
        pil_pred = Image.fromarray(pred).resize(pil_img.size, Image.BILINEAR)
        pred = np.array(pil_pred, dtype=np.float32)
    return pred


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    ap.add_argument("--qualities", type=int, nargs="+", default=QUALITIES)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_TARGETS)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "nyu_isolation_dpt.csv"))
    ap.add_argument("--out_u_npz", type=str,
                    default=str(OUT_DIR / "nyu_isolation_dpt_U.npz"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_images, args.tau, args.n_samples, args.qualities = 4, [0.4, 1.6], 4, [4]

    print(f"Device {DEVICE}, qualities {args.qualities}, tau {args.tau}, "
          f"n_samples {args.n_samples}, n_images {args.n_images}", flush=True)

    print(f"Loading the NYU Depth v2 labelled set from {NYU_PATH}", flush=True)
    f = h5py.File(NYU_PATH, "r")
    nyu_imgs   = f["images"]    # (1449, 3, 640, 480) uint8 (W-major)
    nyu_depths = f["depths"]    # (1449, 640, 480) float32
    print(f"  NYU shape: imgs {nyu_imgs.shape}, depths {nyu_depths.shape}",
          flush=True)

    indices = load_nyu_indices(args.n_images)
    print(f"Selected {len(indices)} images, first {indices[:5]}", flush=True)

    print(f"Loading depth model ({DPT_CKPT})", flush=True)
    dpt_proc = AutoImageProcessor.from_pretrained(DPT_CKPT)
    dpt = AutoModelForDepthEstimation.from_pretrained(DPT_CKPT).to(DEVICE).eval()
    for p in dpt.parameters():
        p.requires_grad_(False)

    print("Loading LPIPS-VGG", flush=True)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["image_id", "quality", "bpp", "pattern", "tau_base",
                  "sample_idx", "U_image", "D", "P",
                  "AbsRel", "RMSE_log",
                  "p_fg", "absrel_clean"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    rng_noise = np.random.default_rng(1)
    U_npz = {}
    skipped = 0

    for q in args.qualities:
        print(f"\nquality {q}", flush=True)
        codec = bmshj2018_factorized(quality=q, pretrained=True).to(DEVICE).eval()

        for i_img, idx in enumerate(indices):
            img_np = np.transpose(nyu_imgs[int(idx)], (2, 1, 0))  # (H, W, 3)
            depth_np = np.transpose(nyu_depths[int(idx)], (1, 0))  # (H, W)

            pil = Image.fromarray(img_np).convert("RGB").resize(
                (IMG_SIZE, IMG_SIZE), Image.BILINEAR)
            x = TF.to_tensor(pil).unsqueeze(0).to(DEVICE)
            depth_resized = np.array(
                Image.fromarray(depth_np).resize((IMG_SIZE, IMG_SIZE),
                                                 Image.NEAREST),
                dtype=np.float32)
            valid = (depth_resized > 0.1) & (depth_resized < 10.0)

            if valid.sum() < 1000:
                skipped += 1
                continue

            # Foreground: the nearer half of the valid pixels, standing in for the VOC foreground
            v_pix = (depth_resized > 0.1) & (depth_resized < 10.0)
            if v_pix.sum() > 0:
                med_d = float(np.median(depth_resized[v_pix]))
                fg_pix = (depth_resized < med_d) & v_pix
            else:
                fg_pix = np.zeros_like(depth_resized, dtype=bool)

            with torch.no_grad():
                y  = codec.g_a(x)
                yq = torch.round(y)
            H, W = yq.shape[-2:]
            fg_mask_lat = fg_latent_mask(fg_pix, (H, W)).to(DEVICE)
            p_fg = float(fg_mask_lat.mean().item())

            n_pix = x.shape[-2] * x.shape[-1]
            with torch.no_grad():
                bits_str = codec.compress(x)
            bits = sum(len(s[0]) * 8 for s in bits_str["strings"])
            bpp = bits / n_pix

            with torch.no_grad():
                x_det = torch.clamp(codec.g_s(yq), 0, 1)
            d_pred_clean = run_dpt(dpt, dpt_proc, tensor_to_pil(x_det[0]))
            absrel_clean, _ = absrel_logRMSE(d_pred_clean, depth_resized, valid)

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
                    U_npz[f"{int(idx)}__{q}__{pattern}__{tau_base:.3f}"] = \
                        downsample_map(U_field)

                    for k in range(samples.shape[0]):
                        xhat = samples[k:k+1]
                        with torch.no_grad():
                            D = ((x - xhat) ** 2).mean().item()
                            P = lpips_fn(2*x - 1, 2*xhat - 1).item()
                        d_pred = run_dpt(dpt, dpt_proc, tensor_to_pil(xhat[0]))
                        absrel, rmse_log = absrel_logRMSE(
                            d_pred, depth_resized, valid)
                        writer.writerow(dict(
                            image_id=int(idx), quality=q,
                            bpp=float(bpp), pattern=pattern,
                            tau_base=float(tau_base),
                            sample_idx=int(k),
                            U_image=float(U_image),
                            D=float(D), P=float(P),
                            AbsRel=float(absrel),
                            RMSE_log=float(rmse_log),
                            p_fg=p_fg,
                            absrel_clean=float(absrel_clean),
                        ))
                    csv_file.flush()

            if (i_img + 1) % 5 == 0 or i_img == 0:
                print(f"  q={q}  img {i_img+1}/{len(indices)}  "
                      f"bpp={bpp:.3f}  p_fg={p_fg:.2f}  "
                      f"AbsRel_clean={absrel_clean:.3f}", flush=True)

        del codec
        torch.cuda.empty_cache()

    csv_file.close()
    np.savez_compressed(args.out_u_npz, **U_npz)
    print(f"\nSaved {args.out_csv}")
    print(f"Saved {args.out_u_npz}  ({len(U_npz)} maps)")
    print(f"Skipped {skipped} images")


if __name__ == "__main__":
    main()
