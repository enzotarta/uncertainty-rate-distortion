"""Evaluate a variance head trained with finetune_bmshj_learnable_u.py on VOC val:
sample reconstructions from the frozen codec plus the learned noise and log U,
Phi_fg = mean(fg * U), bpp and DeepLabV3 mIoU. With --renorm_target the noise
is rescaled so that every head has the same mean U.
"""
import argparse
import csv
import math
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.datasets import VOCSegmentation
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights,
    deeplabv3_resnet101,
)

from compressai.zoo import bmshj2018_factorized
from finetune_bmshj_learnable_u import VarianceHead

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR   = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--ckpt", type=str, required=True)
    ap.add_argument("--tag", type=str, required=True,
                     help="config label, e.g. ut0.05_la20")
    ap.add_argument("--n_images", type=int, default=150)
    ap.add_argument("--n_samples", type=int, default=8)
    ap.add_argument("--src_res", type=int, default=480)
    ap.add_argument("--out_csv", type=str,
                    default=str(OUT_DIR / "learnable_u_eval.csv"))
    ap.add_argument("--renorm_target", type=float, default=None,
                     help="if set, rescale U(p) in each image so that its mean "
                          "equals this value before sampling; the budget and "
                          "allocation terms compete during training, so the mean "
                          "U of a trained head falls below U_target")
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()

    if args.smoke:
        args.n_images, args.n_samples = 4, 3

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    rng = np.random.RandomState(0)
    indices = rng.choice(len(voc), size=min(args.n_images, len(voc)), replace=False)

    codec = bmshj2018_factorized(quality=args.quality, pretrained=True).to(DEVICE).eval()
    head = VarianceHead().to(DEVICE)
    head.load_state_dict(torch.load(args.ckpt, map_location=DEVICE))
    head.eval()

    seg = deeplabv3_resnet101(
        weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1).to(DEVICE).eval()

    rows = []
    with torch.no_grad():
        for k, idx in enumerate(indices):
            img_pil, tgt_pil = voc[int(idx)]
            img_pil = img_pil.convert("RGB").resize(
                (args.src_res, args.src_res), Image.BILINEAR)
            tgt_pil = tgt_pil.resize((args.src_res, args.src_res), Image.NEAREST)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)
            tgt = torch.from_numpy(np.array(tgt_pil, dtype=np.int64)).to(DEVICE)
            mask = ((tgt > 0) & (tgt != 255)).float().unsqueeze(0).unsqueeze(0)

            out = codec(x)
            x_hat = out["x_hat"].clamp(0, 1)
            num_pix = x.shape[-2] * x.shape[-1]
            bpp = float(sum(
                torch.log(l).sum() / (-math.log(2) * num_pix)
                for l in out["likelihoods"].values()
            ))

            logvar = head(x_hat)
            U_field = torch.exp(logvar)
            if args.renorm_target is not None:
                # The encoder and the decoder can both compute the mean of U
                # from the decoded x_hat with the same frozen head, so the
                # rescaling costs no rate, like U_field itself.
                scale = args.renorm_target / U_field.mean().clamp_min(1e-12)
                U_field = U_field * scale
            u_mean = float(U_field.mean().item())
            phi_fg = float((mask * U_field).mean().item())

            for s in range(args.n_samples):
                eps = torch.randn_like(U_field)
                sigma = torch.sqrt(U_field)
                x_stoch = (x_hat + sigma * eps).clamp(0, 1)

                inp = (x_stoch - IMAGENET_MEAN) / IMAGENET_STD
                pred = seg(inp)["out"].argmax(1)[0]
                miou = per_image_iou(pred, tgt)

                rows.append(dict(
                    tag=args.tag, image_idx=int(idx), sample_idx=s,
                    bpp=bpp, u_mean=u_mean, phi_fg=phi_fg, mIoU_dl=miou,
                ))
            if (k + 1) % 25 == 0:
                print(f"{k+1}/{len(indices)} images done", flush=True)

    out_path = Path(args.out_csv)
    write_header = not out_path.exists()
    with open(out_path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        if write_header:
            w.writeheader()
        w.writerows(rows)
    print(f"Appended {len(rows)} rows to {out_path}")


if __name__ == "__main__":
    main()
