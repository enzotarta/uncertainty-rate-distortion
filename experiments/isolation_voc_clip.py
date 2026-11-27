"""isolation_voc_spatial.py with CLIP-B/16 zero-shot classification over the 20
VOC classes. The target is the largest non-background class and the noise mask
is its GT mask. Logs top-1 correctness and the cosine similarity to the true
class.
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

from compressai.zoo import bmshj2018_factorized
from transformers import CLIPModel, CLIPProcessor
import lpips

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITIES   = [2, 4, 6]
TAU_TARGETS = [0.4, 0.8, 1.6]
N_SAMPLES   = 10
N_IMAGES    = 300
MAP_RES     = 120
IMG_SIZE    = 480

CLIP_CKPT   = "openai/clip-vit-base-patch16"
DEVICE      = torch.device("cuda:0")

VOC_CLASSES = ["background", "aeroplane", "bicycle", "bird", "boat",
               "bottle", "bus", "car", "cat", "chair", "cow",
               "diningtable", "dog", "horse", "motorbike", "person",
               "pottedplant", "sheep", "sofa", "train", "tvmonitor"]


def voc_target_to_class(target_pil, size):
    arr = np.array(target_pil.resize((size, size), Image.NEAREST), dtype=np.int64)
    return torch.from_numpy(arr)


def primary_class_and_mask(target_np, ignore=255):
    """Returns (class_idx, fg_mask_bool [H,W]) for the largest non-bg
    non-ignore class, or None if no usable class."""
    labels, counts = np.unique(target_np, return_counts=True)
    keep = (labels != 0) & (labels != ignore)
    if not keep.any(): return None
    labels = labels[keep]; counts = counts[keep]
    idx = int(labels[np.argmax(counts)])
    if int(np.max(counts)) < 200: return None
    mask = (target_np == idx)
    return idx, mask


def fg_latent_mask_from_pix(fg_pix_bool, latent_hw):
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
        if p < 1e-3: return noise * tau_base
        return noise * (tau_base / np.sqrt(p)) * mask.unsqueeze(0).unsqueeze(0)
    if pattern == "bg_only":
        bg = 1.0 - mask
        p = float(bg.mean().item())
        if p < 1e-3: return noise * tau_base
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


def clip_classify(clip, clip_proc, pil_img, text_emb_norm):
    """Returns (sims [n_class], top1_idx)."""
    inp = clip_proc(images=pil_img, return_tensors="pt").to(DEVICE)
    with torch.no_grad():
        vm_out = clip.vision_model(**inp)
        img_feat = clip.visual_projection(vm_out.pooler_output)
        img_feat = img_feat / img_feat.norm(dim=-1, keepdim=True)
        sims = (img_feat @ text_emb_norm.T)[0]
    return sims.cpu().numpy(), int(sims.argmax().item())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    ap.add_argument("--qualities", type=int, nargs="+", default=QUALITIES)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_TARGETS)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "voc_isolation_clip.csv"))
    ap.add_argument("--out_u_npz", type=str,
                    default=str(OUT_DIR / "voc_isolation_clip_U.npz"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_images, args.tau, args.n_samples, args.qualities = 4, [0.4, 1.6], 4, [4]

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

    print(f"Loading CLIP ({CLIP_CKPT})", flush=True)
    clip_proc = CLIPProcessor.from_pretrained(CLIP_CKPT)
    clip = CLIPModel.from_pretrained(CLIP_CKPT, use_safetensors=True).to(DEVICE).eval()
    for p in clip.parameters():
        p.requires_grad_(False)

    # Precompute text embeddings for all VOC classes (skip background)
    prompts = [f"a photo of a {c.replace('diningtable','dining table').replace('pottedplant','potted plant').replace('tvmonitor','tv monitor')}"
               for c in VOC_CLASSES[1:]]
    text_inp = clip_proc(text=prompts, return_tensors="pt", padding=True).to(DEVICE)
    with torch.no_grad():
        tm_out = clip.text_model(**text_inp)
        text_feat = clip.text_projection(tm_out.pooler_output)
        text_feat = text_feat / text_feat.norm(dim=-1, keepdim=True)
    print(f"Built text embeddings for {len(prompts)} VOC classes",
          flush=True)

    print("Loading LPIPS-VGG", flush=True)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["image_id", "quality", "bpp", "pattern", "tau_base",
                  "sample_idx", "U_image", "D", "P",
                  "primary_class", "primary_class_idx",
                  "top1_idx", "top1_correct",
                  "sim_gt", "sim_pred",
                  "p_fg", "top1_clean", "sim_gt_clean"]
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    rng_noise = np.random.default_rng(1)
    U_npz = {}
    skipped = 0

    for q in args.qualities:
        print(f"\nquality {q}", flush=True)
        codec = bmshj2018_factorized(quality=q, pretrained=True).to(DEVICE).eval()

        for i_img, (img_pil, target_pil) in enumerate(voc_subset):
            target_np = np.array(target_pil.resize((IMG_SIZE, IMG_SIZE),
                                                   Image.NEAREST), dtype=np.int64)
            picked = primary_class_and_mask(target_np)
            if picked is None:
                skipped += 1
                continue
            cls_idx, cls_mask = picked   # cls_idx from 1 to 20; the text embeddings exclude background
            gt_text_idx = cls_idx - 1
            primary_name = VOC_CLASSES[cls_idx]

            img_pil = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE),
                                                    Image.BILINEAR)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                y  = codec.g_a(x)
                yq = torch.round(y)
            H, W = yq.shape[-2:]
            fg_mask_lat = fg_latent_mask_from_pix(cls_mask, (H, W)).to(DEVICE)
            p_fg = float(fg_mask_lat.mean().item())

            n_pix = x.shape[-2] * x.shape[-1]
            with torch.no_grad():
                bits_str = codec.compress(x)
            bits = sum(len(s[0]) * 8 for s in bits_str["strings"])
            bpp = bits / n_pix

            with torch.no_grad():
                x_det = torch.clamp(codec.g_s(yq), 0, 1)
            sims_clean, top1_clean = clip_classify(
                clip, clip_proc, tensor_to_pil(x_det[0]), text_feat)
            sim_gt_clean = float(sims_clean[gt_text_idx])
            top1_clean_correct = int(top1_clean == gt_text_idx)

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
                    U_npz[f"{int(indices[i_img])}__{q}__{pattern}__{tau_base:.3f}"] = \
                        downsample_map(U_field)

                    for k in range(samples.shape[0]):
                        xhat = samples[k:k+1]
                        with torch.no_grad():
                            D = ((x - xhat) ** 2).mean().item()
                            P = lpips_fn(2*x - 1, 2*xhat - 1).item()
                        sims, top1 = clip_classify(
                            clip, clip_proc, tensor_to_pil(xhat[0]), text_feat)
                        writer.writerow(dict(
                            image_id=int(indices[i_img]), quality=q,
                            bpp=float(bpp), pattern=pattern,
                            tau_base=float(tau_base),
                            sample_idx=int(k),
                            U_image=float(U_image),
                            D=float(D), P=float(P),
                            primary_class=primary_name,
                            primary_class_idx=int(cls_idx),
                            top1_idx=int(top1),
                            top1_correct=int(top1 == gt_text_idx),
                            sim_gt=float(sims[gt_text_idx]),
                            sim_pred=float(sims[top1]),
                            p_fg=p_fg,
                            top1_clean=int(top1_clean_correct),
                            sim_gt_clean=float(sim_gt_clean),
                        ))
                    csv_file.flush()

            if (i_img + 1) % 5 == 0 or i_img == 0:
                print(f"  q={q}  img {i_img+1}/{len(voc_subset)}  "
                      f"bpp={bpp:.3f}  primary={primary_name}  "
                      f"sim_gt_clean={sim_gt_clean:.3f}  top1_clean={top1_clean_correct}",
                      flush=True)

        del codec
        torch.cuda.empty_cache()

    csv_file.close()
    np.savez_compressed(args.out_u_npz, **U_npz)
    print(f"\nSaved {args.out_csv}")
    print(f"Saved {args.out_u_npz}  ({len(U_npz)} maps)")
    print(f"Skipped {skipped} images")


if __name__ == "__main__":
    main()
