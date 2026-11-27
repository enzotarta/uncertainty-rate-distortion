"""Main isolation experiment on VOC val. Gaussian noise is added to the bmshj2018
(or cheng2020) latent on the foreground only, on the background only, or
uniformly, scaled so that the injected variance is the same, and DeepLabV3-R101
and FCN-R50 segment the decoded images. partial_r<r> patterns put a share r^2
of the variance on the foreground. Besides the CSV, the per-pixel U maps and
each model's gradient saliency are saved at 120 x 120 (fp16).
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Subset
from torchvision.datasets import VOCSegmentation
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    FCN_ResNet50_Weights,
    deeplabv3_resnet101,
    fcn_resnet50,
)

from compressai.zoo import bmshj2018_factorized, cheng2020_anchor
import lpips

CODEC_FACTORIES = {
    "bmshj2018": bmshj2018_factorized,
    "cheng2020": cheng2020_anchor,
}

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITIES   = [2, 4, 6]
TAU_TARGETS = [0.4, 0.8, 1.6]
N_SAMPLES   = 10
N_IMAGES    = 150
MAP_RES     = 120                            # save U/saliency at 120x120 fp16

# cheng2020-anchor needs H and W divisible by 64 (16 for the analysis
# transform, 4 more for the hyperprior); 480 is not, 512 is.
CODEC_RESIZE = {
    "bmshj2018": 480,
    "cheng2020": 512,
}

DEVICE = torch.device("cuda:0")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def voc_target_to_class(target_pil, size):
    target_pil = target_pil.resize((size, size), Image.NEAREST)
    arr = np.array(target_pil, dtype=np.int64)
    return torch.from_numpy(arr)


def per_image_iou(pred, target, n_classes=21, ignore_index=255):
    valid = target != ignore_index
    ious = []
    for c in range(n_classes):
        p_c = (pred == c) & valid
        t_c = (target == c) & valid
        union = (p_c | t_c).sum().item()
        if union == 0:
            continue
        ious.append((p_c & t_c).sum().item() / union)
    return float(np.mean(ious)) if ious else float("nan")


def fg_latent_mask(target, latent_hw):
    H, W = target.shape
    h, w = latent_hw
    fg_pix = ((target > 0) & (target != 255)).float().unsqueeze(0).unsqueeze(0)
    fg_lat = F.interpolate(fg_pix, size=(h, w), mode="bilinear",
                           align_corners=False)[0, 0]
    return (fg_lat > 0.5).float()


def make_pattern(yq, mask, tau_base, pattern, rng):
    h, w = yq.shape[-2:]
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
    if pattern.startswith("partial_r"):
        # Continuous fg/bg allocation, r in [0,1]: r=0 gives bg_only and
        # r=1 gives fg_only, mixing two independent fields of unit mean variance with
        # weights r and sqrt(1-r^2) so the total injected variance stays
        # tau_base^2 regardless of r (realised fg-variance share = r^2).
        r = float(pattern[len("partial_r"):])
        fg_field = make_pattern(yq, mask, 1.0, "fg_only", rng)
        n2 = rng.normal(size=yq.shape).astype(np.float32)
        bg_noise = torch.from_numpy(n2).to(yq.device)
        bg = 1.0 - mask
        p_bg = float(bg.mean().item())
        bg_field = bg_noise if p_bg < 1e-3 else bg_noise / np.sqrt(p_bg) * bg.unsqueeze(0).unsqueeze(0)
        return tau_base * (r * fg_field + np.sqrt(max(0.0, 1 - r ** 2)) * bg_field)
    raise ValueError(pattern)


def normalize_for_seg(x):
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def saliency_map(seg_model, x_det, target):
    """w_f(p) = || d L_CE(f(x_det), y_GT) / d x ||^2 summed over channels.
    Returns [H, W] tensor on DEVICE."""
    x_det = x_det.detach().clone().requires_grad_(True)
    seg_model.zero_grad(set_to_none=True)
    logits = seg_model(normalize_for_seg(x_det))["out"]            # [1, C, H, W]
    valid = (target != 255)
    if valid.sum() == 0:
        return torch.zeros(x_det.shape[-2:], device=x_det.device)
    target_c = target.clone()
    target_c[~valid] = 0
    loss = F.cross_entropy(logits, target_c.unsqueeze(0),
                           ignore_index=255, reduction="mean")
    loss.backward()
    g = x_det.grad.detach()                                        # [1, 3, H, W]
    return (g * g).sum(dim=1)[0]                                   # [H, W]


def downsample_map(m, res=MAP_RES):
    """Bilinear-downsample a [H, W] map to [res, res], return fp16 numpy."""
    out = F.interpolate(m.unsqueeze(0).unsqueeze(0).float(),
                        size=(res, res), mode="bilinear",
                        align_corners=False)[0, 0]
    return out.detach().cpu().numpy().astype(np.float16)


def phi_at_full_res(saliency_full, U_full):
    """Phi_f = sum_p w_f(p) * U(p) at native pixel grid (no downsampling)."""
    return float((saliency_full * U_full).sum().item())


@torch.no_grad()
def encode_and_decode(codec, x, yq_plus_noise):
    return torch.clamp(codec.g_s(yq_plus_noise), 0, 1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    ap.add_argument("--qualities", type=int, nargs="+", default=QUALITIES)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_TARGETS)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "voc_isolation_spatial.csv"))
    ap.add_argument("--out_u_npz", type=str,
                    default=str(OUT_DIR / "voc_isolation_U.npz"))
    ap.add_argument("--out_w_npz", type=str,
                    default=str(OUT_DIR / "voc_isolation_W.npz"))
    ap.add_argument("--codec", type=str, default="bmshj2018",
                    choices=list(CODEC_FACTORIES.keys()))
    ap.add_argument("--patterns", type=str, nargs="+",
                    default=["uniform", "fg_only", "bg_only"],
                    help="e.g. uniform fg_only bg_only partial_r0.25 partial_r0.5 partial_r0.75")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_images, args.tau, args.n_samples = 4, [0.4, 1.6], 4

    print(f"Device {DEVICE}, qualities {args.qualities}, tau {args.tau}, "
          f"n_samples {args.n_samples}, n_images {args.n_images}", flush=True)

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    rng_idx = np.random.default_rng(0)
    indices = rng_idx.choice(len(voc), size=min(args.n_images, len(voc)),
                             replace=False)
    indices.sort()
    voc_subset = Subset(voc, indices.tolist())
    print(f"Selected {len(indices)} images, first {indices[:5]}", flush=True)

    print("Loading DeepLabV3-ResNet101", flush=True)
    seg_dl = deeplabv3_resnet101(
        weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    ).to(DEVICE)
    print("Loading FCN-ResNet50", flush=True)
    seg_fcn = fcn_resnet50(
        weights=FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1
    ).to(DEVICE)
    seg_models = {"dl": seg_dl, "fcn": seg_fcn}
    for m in seg_models.values():
        m.eval()
        for p in m.parameters():
            p.requires_grad_(False)

    print("Loading LPIPS-VGG", flush=True)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["image_id", "quality", "bpp", "pattern", "tau_base",
                  "sample_idx", "U_image", "D", "P",
                  "mIoU_dl", "Phi_dl",
                  "mIoU_fcn", "Phi_fcn",
                  "p_fg"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    rng_noise = np.random.default_rng(1)
    U_npz = {}                              # one 120x120 fp16 map per key
    W_npz = {}                              # one 120x120 fp16 map per key

    codec_factory = CODEC_FACTORIES[args.codec]
    img_size = CODEC_RESIZE[args.codec]
    print(f"Codec: {args.codec}, img_size: {img_size}", flush=True)

    for q in args.qualities:
        print(f"\nquality {q}", flush=True)
        codec = codec_factory(quality=q, pretrained=True).to(DEVICE).eval()

        for i_img, (img_pil, target_pil) in enumerate(voc_subset):
            img_pil = img_pil.convert("RGB").resize((img_size, img_size),
                                                    Image.BILINEAR)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)
            target = voc_target_to_class(target_pil, img_size).to(DEVICE)

            with torch.no_grad():
                y  = codec.g_a(x)
                yq = torch.round(y)
            H, W = yq.shape[-2:]
            fg_mask = fg_latent_mask(target, (H, W)).to(DEVICE)
            p_fg    = float(fg_mask.mean().item())

            n_pix = x.shape[-2] * x.shape[-1]
            with torch.no_grad():
                bits_str = codec.compress(x)
            bits = sum(len(s[0]) * 8 for s in bits_str["strings"])
            bpp = bits / n_pix

            with torch.no_grad():
                x_det = torch.clamp(codec.g_s(yq), 0, 1)

            saliency = {}
            for name, model in seg_models.items():
                w = saliency_map(model, x_det, target)
                saliency[name] = w
                W_npz[f"{int(indices[i_img])}__{q}__{name}"] = downsample_map(w)

            for tau_base in args.tau:
                for pattern in args.patterns:
                    samples = []
                    with torch.no_grad():
                        for _ in range(args.n_samples):
                            noise = make_pattern(yq, fg_mask, tau_base,
                                                 pattern, rng_noise)
                            xhat = encode_and_decode(codec, x, yq + noise)
                            samples.append(xhat)
                        samples = torch.cat(samples, dim=0)        # [K,3,H,W]

                    U_field = samples.var(dim=0, unbiased=False).mean(dim=0)
                    U_image = float(U_field.mean().item())
                    U_npz[f"{int(indices[i_img])}__{q}__{pattern}__{tau_base:.3f}"] = \
                        downsample_map(U_field)

                    phi = {name: phi_at_full_res(saliency[name], U_field)
                           for name in seg_models}

                    for k in range(samples.shape[0]):
                        xhat = samples[k:k+1]
                        with torch.no_grad():
                            D = ((x - xhat) ** 2).mean().item()
                            P = lpips_fn(2*x - 1, 2*xhat - 1).item()
                            x_norm = normalize_for_seg(xhat)
                            pred_dl  = seg_dl(x_norm)["out"].argmax(dim=1)[0]
                            pred_fcn = seg_fcn(x_norm)["out"].argmax(dim=1)[0]
                        miou_dl  = per_image_iou(pred_dl,  target)
                        miou_fcn = per_image_iou(pred_fcn, target)
                        writer.writerow(dict(
                            image_id=int(indices[i_img]), quality=q,
                            bpp=float(bpp), pattern=pattern,
                            tau_base=float(tau_base),
                            sample_idx=int(k),
                            U_image=float(U_image),
                            D=float(D), P=float(P),
                            mIoU_dl=float(miou_dl),
                            Phi_dl=float(phi["dl"]),
                            mIoU_fcn=float(miou_fcn),
                            Phi_fcn=float(phi["fcn"]),
                            p_fg=p_fg,
                        ))
                    csv_file.flush()

            if (i_img + 1) % 5 == 0 or i_img == 0:
                print(f"  q={q}  img {i_img+1}/{len(voc_subset)}  "
                      f"bpp={bpp:.3f}  p_fg={p_fg:.2f}", flush=True)

        del codec
        torch.cuda.empty_cache()

    csv_file.close()
    np.savez_compressed(args.out_u_npz, **U_npz)
    np.savez_compressed(args.out_w_npz, **W_npz)
    print(f"\nSaved {args.out_csv}")
    print(f"Saved {args.out_u_npz}  ({len(U_npz)} maps)")
    print(f"Saved {args.out_w_npz}  ({len(W_npz)} maps)")


if __name__ == "__main__":
    main()
