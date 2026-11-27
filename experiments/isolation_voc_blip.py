"""isolation_voc_spatial.py with BLIP captioning as the downstream task. The
metric is BLEU-1 between the caption of each noisy reconstruction and the
caption of the noise-free one.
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
from transformers import BlipProcessor, BlipForConditionalGeneration
import lpips

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITIES   = [4]                            # one rate to keep cost bounded
TAU_TARGETS = [0.4, 0.8, 1.6]
N_SAMPLES   = 5
N_IMAGES    = 300
MAP_RES     = 120
IMG_SIZE    = 480

BLIP_CKPT   = "Salesforce/blip-image-captioning-base"
DEVICE      = torch.device("cuda:0")


def voc_target_to_class(t, size):
    arr = np.array(t.resize((size, size), Image.NEAREST), dtype=np.int64)
    return torch.from_numpy(arr)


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


def normalise_text(s):
    import re
    s = s.lower()
    s = re.sub(r"[^a-z' ]", " ", s)
    return " ".join(s.split())


def bleu1(ref, hyp):
    """Unigram BLEU with brevity penalty (no smoothing)."""
    ref_w = normalise_text(ref).split()
    hyp_w = normalise_text(hyp).split()
    if not hyp_w or not ref_w:
        return 0.0
    from collections import Counter
    ref_c = Counter(ref_w); hyp_c = Counter(hyp_w)
    overlap = sum((ref_c & hyp_c).values())
    p = overlap / len(hyp_w)
    bp = min(1.0, np.exp(1.0 - len(ref_w) / max(len(hyp_w), 1)))
    return float(bp * p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    ap.add_argument("--qualities", type=int, nargs="+", default=QUALITIES)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_TARGETS)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "voc_isolation_blip.csv"))
    ap.add_argument("--out_u_npz", type=str,
                    default=str(OUT_DIR / "voc_isolation_blip_U.npz"))
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    if args.smoke:
        args.n_images, args.tau, args.n_samples = 4, [0.4, 1.6], 3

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

    print(f"Loading BLIP ({BLIP_CKPT})", flush=True)
    blip_proc = BlipProcessor.from_pretrained(BLIP_CKPT)
    blip = BlipForConditionalGeneration.from_pretrained(BLIP_CKPT, use_safetensors=True).to(DEVICE).eval()
    for p in blip.parameters():
        p.requires_grad_(False)

    print("Loading LPIPS-VGG", flush=True)
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).to(DEVICE).eval()

    csv_file = open(args.out_csv, "w", newline="")
    fieldnames = ["image_id", "quality", "bpp", "pattern", "tau_base",
                  "sample_idx", "U_image", "D", "P",
                  "BLEU1", "p_fg", "caption", "caption_clean"]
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
            fg_pix = (target_np > 0) & (target_np != 255)
            if fg_pix.sum() < 200:
                skipped += 1; continue

            img_pil = img_pil.convert("RGB").resize((IMG_SIZE, IMG_SIZE),
                                                    Image.BILINEAR)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)

            with torch.no_grad():
                y  = codec.g_a(x)
                yq = torch.round(y)
            H, W = yq.shape[-2:]
            fg_mask_lat = fg_latent_mask_from_pix(fg_pix, (H, W)).to(DEVICE)
            p_fg = float(fg_mask_lat.mean().item())

            n_pix = x.shape[-2] * x.shape[-1]
            with torch.no_grad():
                bits_str = codec.compress(x)
            bits = sum(len(s[0]) * 8 for s in bits_str["strings"])
            bpp = bits / n_pix

            with torch.no_grad():
                x_det = torch.clamp(codec.g_s(yq), 0, 1)
            cinp = blip_proc(images=tensor_to_pil(x_det[0]), return_tensors="pt").to(DEVICE)
            with torch.no_grad():
                ids = blip.generate(**cinp, max_new_tokens=24, num_beams=1)
            cap_clean = blip_proc.decode(ids[0], skip_special_tokens=True)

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
                        cinp = blip_proc(images=tensor_to_pil(xhat[0]),
                                         return_tensors="pt").to(DEVICE)
                        with torch.no_grad():
                            ids = blip.generate(**cinp, max_new_tokens=24, num_beams=1)
                        cap = blip_proc.decode(ids[0], skip_special_tokens=True)
                        b1 = bleu1(cap_clean, cap)
                        writer.writerow(dict(
                            image_id=int(indices[i_img]), quality=q,
                            bpp=float(bpp), pattern=pattern,
                            tau_base=float(tau_base),
                            sample_idx=int(k),
                            U_image=float(U_image),
                            D=float(D), P=float(P),
                            BLEU1=float(b1), p_fg=p_fg,
                            caption=cap, caption_clean=cap_clean,
                        ))
                    csv_file.flush()

            if (i_img + 1) % 5 == 0 or i_img == 0:
                print(f"  q={q}  img {i_img+1}/{len(voc_subset)}  "
                      f"bpp={bpp:.3f}  p_fg={p_fg:.2f}  cap_clean={cap_clean!r}",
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
