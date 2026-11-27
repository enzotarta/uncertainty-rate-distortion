"""Rate per unit area that the pretrained codecs spend on the VOC foreground
relative to the background. Bits are -log2 of the likelihoods of the latent y
(forward pass, no entropy coding; the cheng2020 hyperlatent is not counted) summed
over channels; the GT mask is downsampled to the latent grid.

  concentration = (bits_fg / area_fg) / (bits_bg / area_bg)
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

from compressai.zoo import bmshj2018_factorized, cheng2020_anchor

CODEC_FACTORY = {"bmshj": bmshj2018_factorized, "cheng": cheng2020_anchor}

HERE = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--n_images", type=int, default=150)
    ap.add_argument("--resize", type=int, default=512)
    ap.add_argument("--out_csv", type=str,
                     default=str(OUT_DIR / "fg_bit_concentration.csv"))
    args = ap.parse_args()

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    rng = np.random.default_rng(0)
    indices = rng.choice(len(voc), size=min(args.n_images, len(voc)), replace=False)
    indices.sort()
    subset = Subset(voc, indices.tolist())
    print(f"Selected {len(indices)} VOC val images", flush=True)

    codecs = {}
    for fam in ["bmshj", "cheng"]:
        m = CODEC_FACTORY[fam](quality=args.quality, pretrained=True).to(DEVICE).eval()
        codecs[fam] = m

    rows = []
    with torch.no_grad():
        for i, (img_pil, tgt_pil) in enumerate(subset):
            img_pil = img_pil.convert("RGB").resize((args.resize, args.resize), Image.BILINEAR)
            tgt_pil = tgt_pil.resize((args.resize, args.resize), Image.NEAREST)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)
            tgt = torch.from_numpy(np.array(tgt_pil, dtype=np.int64)).to(DEVICE)
            fg_pix = ((tgt > 0) & (tgt != 255)).float()
            p_fg = float(fg_pix.mean().item())

            for fam, codec in codecs.items():
                out = codec(x)
                y_lik = out["likelihoods"]["y"]              # [1, C, h, w]
                bits_pos = (-torch.log2(y_lik.clamp_min(1e-12))).sum(dim=1)[0]  # [h, w]
                h, w = bits_pos.shape
                fg_lat = F.interpolate(fg_pix.view(1, 1, *fg_pix.shape),
                                        size=(h, w), mode="bilinear",
                                        align_corners=False)[0, 0]
                fg_mask = fg_lat > 0.5
                area_fg = fg_mask.float().mean().item()
                if area_fg < 1e-3 or area_fg > 1 - 1e-3:
                    continue
                bits_fg = bits_pos[fg_mask].mean().item()
                bits_bg = bits_pos[~fg_mask].mean().item()
                concentration = bits_fg / max(bits_bg, 1e-8)
                total_bpp = float(bits_pos.sum().item() / (args.resize ** 2))

                rows.append(dict(
                    image_id=int(indices[i]), family=fam, p_fg=p_fg,
                    area_fg_latent=area_fg, bits_fg=bits_fg, bits_bg=bits_bg,
                    concentration=concentration, total_bpp=total_bpp,
                ))
            if (i + 1) % 25 == 0:
                print(f"{i+1}/{len(subset)} images done", flush=True)

    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Saved {len(rows)} rows to {args.out_csv}")


if __name__ == "__main__":
    main()
