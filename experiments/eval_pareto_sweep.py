"""bpp, PSNR and DeepLabV3 / FCN mIoU on VOC val for every codec listed in a spec
file, one row per (image, codec). Each line of the spec file is
tag,quality,ckpt_path[,family[,metric]]: ckpt_path is relative to the repository
root (empty = CompressAI pretrained weights), family is bmshj or cheng (default
bmshj) and metric selects the CompressAI pretrained weights (default mse), e.g.

  vanilla_q4,4,
  phi_q4_a2,4,data/codec_finetune/bmshj_q4_phi_a2.pth,bmshj
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Subset
from torchvision.datasets import VOCSegmentation
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights, FCN_ResNet50_Weights,
    deeplabv3_resnet101, fcn_resnet50,
)

from compressai.zoo import bmshj2018_factorized, cheng2020_anchor

CODEC_FACTORY = {
    "bmshj": bmshj2018_factorized,
    "cheng": cheng2020_anchor,
}

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_DIR   = HERE.parent / "data" / "downstream_results"

DEVICE = torch.device("cuda:0")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
RESIZE = 480


def voc_target_to_class(target_pil, size):
    arr = np.array(target_pil.resize((size, size), Image.NEAREST), dtype=np.int64)
    return torch.from_numpy(arr)


def per_image_iou(pred, target, n_classes=21, ignore_index=255):
    valid = target != ignore_index
    ious = []
    for c in range(n_classes):
        p_c = (pred == c) & valid
        t_c = (target == c) & valid
        union = (p_c | t_c).sum().item()
        if union == 0: continue
        ious.append((p_c & t_c).sum().item() / union)
    return float(np.mean(ious)) if ious else float("nan")


def normalize_for_seg(x):
    return (x - IMAGENET_MEAN) / IMAGENET_STD


def load_codec(quality, ckpt_path, family="bmshj", metric="mse"):
    codec = CODEC_FACTORY[family](quality=quality, pretrained=True,
                                   metric=metric).to(DEVICE).eval()
    if ckpt_path:
        if not Path(ckpt_path).is_absolute():          # spec paths are relative to the repo root
            ckpt_path = HERE.parent / ckpt_path
        sd = torch.load(ckpt_path, map_location=DEVICE)
        codec.load_state_dict(sd)
    codec.update(force=True)
    return codec


@torch.no_grad()
def encode_decode(codec, x):
    n_pix = x.shape[-2] * x.shape[-1]
    out = codec.compress(x)
    bits = sum(len(s[0]) * 8 for s in out["strings"])
    bpp = bits / n_pix
    rec = codec.decompress(out["strings"], out["shape"])
    return rec["x_hat"].clamp(0, 1), float(bpp)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--codecs", type=str, required=True,
                    help="spec file, one 'tag,quality,ckpt_path[,family[,metric]]' line per codec")
    ap.add_argument("--n_images", type=int, default=300)
    ap.add_argument("--out_csv", type=str, default=str(OUT_DIR / "pareto_sweep.csv"))
    ap.add_argument("--resize", type=int, default=RESIZE,
                    help="resize the input to this square size; cheng2020 needs a multiple of 64")
    args = ap.parse_args()
    resize = args.resize

    codec_specs = []
    with open(args.codecs) as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"): continue
            parts = line.split(",")
            tag = parts[0]
            q   = int(parts[1])
            ck  = parts[2].strip() if len(parts) > 2 else ""
            fam = parts[3].strip() if len(parts) > 3 and parts[3].strip() else "bmshj"
            met = parts[4].strip() if len(parts) > 4 and parts[4].strip() else "mse"
            codec_specs.append((tag, q, ck, fam, met))
    print(f"Codecs to eval: {len(codec_specs)}", flush=True)
    for s in codec_specs: print(f"  {s}", flush=True)

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    rng = np.random.default_rng(0)
    indices = rng.choice(len(voc), size=min(args.n_images, len(voc)),
                         replace=False)
    indices.sort()
    subset = Subset(voc, indices.tolist())
    print(f"Selected {len(indices)} VOC val images", flush=True)

    print("Loading DeepLabV3 and FCN", flush=True)
    seg_dl  = deeplabv3_resnet101(weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1).to(DEVICE).eval()
    seg_fcn = fcn_resnet50(weights=FCN_ResNet50_Weights.COCO_WITH_VOC_LABELS_V1).to(DEVICE).eval()

    csv_file = open(args.out_csv, "w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=[
        "image_id", "codec", "quality", "bpp", "psnr",
        "mIoU_dl", "mIoU_fcn"])
    writer.writeheader()

    # Resize the targets once for all codecs
    targets = {}
    for i, (img_pil, target_pil) in enumerate(subset):
        targets[i] = voc_target_to_class(target_pil, resize).to(DEVICE)

    for tag, q, ck, fam, met in codec_specs:
        print(f"\n{tag}  fam={fam} q={q} metric={met}  ckpt={ck or 'vanilla'}", flush=True)
        codec = load_codec(q, ck, family=fam, metric=met)
        for i, (img_pil, _) in enumerate(subset):
            img_pil = img_pil.convert("RGB").resize((resize, resize), Image.BILINEAR)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)
            xhat, bpp = encode_decode(codec, x)
            mse = ((x - xhat) ** 2).mean().item()
            psnr = 10 * np.log10(1.0 / max(mse, 1e-12))
            with torch.no_grad():
                xn = normalize_for_seg(xhat)
                pred_dl  = seg_dl(xn)["out"].argmax(dim=1)[0]
                pred_fcn = seg_fcn(xn)["out"].argmax(dim=1)[0]
            miou_dl  = per_image_iou(pred_dl,  targets[i])
            miou_fcn = per_image_iou(pred_fcn, targets[i])
            writer.writerow(dict(
                image_id=int(indices[i]), codec=tag, quality=q,
                bpp=float(bpp), psnr=float(psnr),
                mIoU_dl=float(miou_dl), mIoU_fcn=float(miou_fcn)))
            if (i + 1) % 50 == 0:
                print(f"  {tag}: {i+1}/{len(subset)} done", flush=True)
            csv_file.flush()
        del codec; torch.cuda.empty_cache()

    csv_file.close()
    print(f"\nSaved {args.out_csv}")


if __name__ == "__main__":
    main()
