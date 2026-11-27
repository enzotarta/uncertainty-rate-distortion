"""Teaser figure: a VOC image where the Phi-aware codec (q = 4, alpha = 2) gives a better
DeepLabV3 segmentation than vanilla bmshj2018 at the same quality. No noise: both codecs decode
deterministically. If no candidate reaches --min_v_miou, --min_delta and a Phi-aware mIoU of at
least 0.90, the first candidate is used.
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision.datasets import VOCSegmentation
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights, deeplabv3_resnet101,
)

from compressai.zoo import bmshj2018_factorized

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
FIG_DIR = HERE.parent / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)
RESIZE = 480


def voc_palette():
    return np.array([
        [  0,   0,   0], [128,   0,   0], [  0, 128,   0], [128, 128,   0],
        [  0,   0, 128], [128,   0, 128], [  0, 128, 128], [128, 128, 128],
        [ 64,   0,   0], [192,   0,   0], [ 64, 128,   0], [192, 128,   0],
        [ 64,   0, 128], [192,   0, 128], [ 64, 128, 128], [192, 128, 128],
        [  0,  64,   0], [128,  64,   0], [  0, 192,   0], [128, 192,   0],
        [  0,  64, 128],
    ], dtype=np.uint8)


def colour_seg(mask):
    pal = voc_palette()
    out = np.zeros((*mask.shape, 3), dtype=np.uint8)
    for c in range(21):
        out[mask == c] = pal[c]
    out[mask == 255] = (255, 255, 255)
    return out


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


def load_codec(quality, ckpt_path=None):
    codec = bmshj2018_factorized(quality=quality, pretrained=True).to(DEVICE).eval()
    if ckpt_path:
        sd = torch.load(ckpt_path, map_location=DEVICE)
        codec.load_state_dict(sd)
    codec.update(force=True)
    return codec


@torch.no_grad()
def encode_decode(codec, x):
    """Compress and decompress with the entropy coder; return (xhat, bpp)."""
    out = codec.compress(x)
    yhat = codec.decompress(out["strings"], out["shape"])["x_hat"]
    yhat = torch.clamp(yhat, 0, 1)
    n_pix = x.shape[-2] * x.shape[-1]
    n_bits = sum(len(s[0]) * 8 for s in out["strings"])
    return yhat, n_bits / n_pix


@torch.no_grad()
def evaluate_image(image_id, codec_v, codec_p, seg, voc):
    img_pil, target_pil = voc[image_id]
    img_pil = img_pil.convert("RGB").resize((RESIZE, RESIZE), Image.BILINEAR)
    x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)
    target = voc_target_to_class(target_pil, RESIZE).to(DEVICE)

    rec_v, bpp_v = encode_decode(codec_v, x)
    rec_p, bpp_p = encode_decode(codec_p, x)
    pred_v = seg((rec_v - IMAGENET_MEAN) / IMAGENET_STD)["out"].argmax(dim=1)[0]
    pred_p = seg((rec_p - IMAGENET_MEAN) / IMAGENET_STD)["out"].argmax(dim=1)[0]
    miou_v = per_image_iou(pred_v, target)
    miou_p = per_image_iou(pred_p, target)
    return dict(x=x, target=target,
                rec_v=rec_v, bpp_v=bpp_v, pred_v=pred_v, miou_v=miou_v,
                rec_p=rec_p, bpp_p=bpp_p, pred_p=pred_p, miou_p=miou_p)


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=int, nargs="+",
                    default=[92, 527, 603, 1029, 970, 694, 303, 1442])
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--phi_ckpt", type=str,
                    default=str(HERE.parent / "data" / "codec_finetune" / "bmshj_q4_phi_a2.pth"))
    ap.add_argument("--out", type=str,
                    default=str(FIG_DIR / "teaser_natural.pdf"))
    ap.add_argument("--min_v_miou", type=float, default=0.55,
                    help="minimum vanilla mIoU of the chosen image")
    ap.add_argument("--min_delta", type=float, default=0.25,
                    help="minimum mIoU gain of the Phi-aware codec over vanilla")
    args = ap.parse_args()

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=False)
    print(f"Loading vanilla Ballé2018 q={args.quality}")
    codec_v = load_codec(args.quality, ckpt_path=None)
    print(f"Loading Phi-aware Ballé2018 q={args.quality} from {args.phi_ckpt}")
    codec_p = load_codec(args.quality, ckpt_path=args.phi_ckpt)
    print("Loading DeepLabV3-ResNet101")
    seg = deeplabv3_resnet101(
        weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    ).to(DEVICE).eval()

    chosen = None
    for image_id in args.candidates:
        try:
            res = evaluate_image(image_id, codec_v, codec_p, seg, voc)
        except IndexError:
            print(f"  image {image_id}: out of range, skip"); continue
        delta = res["miou_p"] - res["miou_v"]
        print(f"  image {image_id:5d}  bpp_v={res['bpp_v']:.3f} bpp_p={res['bpp_p']:.3f}  "
              f"vanilla_mIoU={res['miou_v']:.2f}  phi_mIoU={res['miou_p']:.2f}  delta={delta:+.2f}")
        if (res["miou_v"] >= args.min_v_miou and delta >= args.min_delta and
            res["miou_p"] >= 0.90):
            chosen = (image_id, res)
            print("  selected")
            break
    if chosen is None:
        print("\nNo candidate met the criteria; using the first one.")
        chosen = (args.candidates[0],
                  evaluate_image(args.candidates[0], codec_v, codec_p, seg, voc))
    image_id, res = chosen

    plt.rcParams["font.family"] = "serif"
    fig, axes = plt.subplots(2, 3, figsize=(9.5, 6.0),
                             gridspec_kw={"wspace": 0.04, "hspace": 0.06})

    # Row 1: reconstructions
    panels_top = [
        ("Original",
         res["x"][0].cpu().permute(1,2,0).numpy().clip(0,1)),
        (f"Vanilla Ballé2018 (bpp={res['bpp_v']:.2f})",
         res["rec_v"][0].cpu().permute(1,2,0).numpy().clip(0,1)),
        (f"$\\Phi$-aware Ballé2018 (bpp={res['bpp_p']:.2f})",
         res["rec_p"][0].cpu().permute(1,2,0).numpy().clip(0,1)),
    ]
    panels_bot = [
        ("GT label",
         colour_seg(res["target"].cpu().numpy())),
        (f"mIoU = {res['miou_v']:.2f}",
         colour_seg(res["pred_v"].cpu().numpy())),
        (f"mIoU = {res['miou_p']:.2f}",
         colour_seg(res["pred_p"].cpu().numpy())),
    ]
    for j, (title, img) in enumerate(panels_top):
        ax = axes[0, j]; ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_title(title, fontsize=11)
    for j, (xlabel, img) in enumerate(panels_bot):
        ax = axes[1, j]; ax.imshow(img)
        ax.set_xticks([]); ax.set_yticks([])
        ax.set_xlabel(xlabel, fontsize=11)
    axes[0, 0].set_ylabel("Reconstruction", fontsize=11)
    axes[1, 0].set_ylabel("Segmentation",  fontsize=11)

    plt.savefig(args.out, bbox_inches="tight")
    print(f"\nSaved {args.out}  (image_id={image_id})")


if __name__ == "__main__":
    main()
