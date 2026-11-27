"""mIoU against decoder noise on VOC val. Each image is coded with bmshj2018
(q = 2, 4, 6) and the quantised latent gets Gaussian noise of std tau before
decoding, several draws per tau. Each draw is scored with MSE, LPIPS and
DeepLabV3-R101 mIoU; U is the per-pixel variance over the draws.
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
    DeepLabV3_ResNet101_Weights,
    deeplabv3_resnet101,
)

from compressai.zoo import bmshj2018_factorized
import lpips

HERE       = Path(__file__).parent
DATA_ROOT  = HERE.parent / "data" / "voc"
OUT_DIR    = HERE.parent / "data" / "downstream_results"
OUT_DIR.mkdir(parents=True, exist_ok=True)

QUALITIES   = [2, 4, 6]                                  # bmshj2018 quality levels
TAU_GRID    = [0.0, 0.10, 0.30, 0.80, 1.60]              # latent-noise std
N_SAMPLES   = 15                                          # stochastic decodes per tau
N_IMAGES    = 150                                         # VOC val subset size
RESIZE      = 480                                         # side of the square input

DEVICE = torch.device("cuda:0")

# ImageNet stats (DeepLabV3 expects this normalisation)
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)


def voc_target_to_class(target_pil, size):
    """Convert a VOC segmentation PNG to an [H, W] long tensor of class indices in [0, 20], 255 for ignored pixels."""
    target_pil = target_pil.resize((size, size), Image.NEAREST)
    arr = np.array(target_pil, dtype=np.int64)
    return torch.from_numpy(arr)


def per_image_iou(pred, target, n_classes=21, ignore_index=255):
    """Mean IoU over the classes present in the prediction or the ground truth. pred, target: [H, W]."""
    valid = target != ignore_index
    ious = []
    for c in range(n_classes):
        p_c = (pred == c) & valid
        t_c = (target == c) & valid
        union = (p_c | t_c).sum().item()
        if union == 0:
            continue
        inter = (p_c & t_c).sum().item()
        ious.append(inter / union)
    return float(np.mean(ious)) if ious else float("nan")


@torch.no_grad()
def measure_bpp(model, x):
    H, W = x.shape[-2], x.shape[-1]
    out = model.compress(x)
    bits = sum(len(s[0]) * 8 for s in out["strings"])
    return bits / (H * W)


@torch.no_grad()
def decode_samples(model, yq, tau, n_samples):
    """Return tensor [n, 3, H, W] in [0, 1].
    For tau = 0 it returns a single deterministic decode (n = 1)."""
    if tau == 0.0:
        return torch.clamp(model.g_s(yq), 0, 1)
    samples = []
    for _ in range(n_samples):
        noise = torch.randn_like(yq) * tau
        samples.append(torch.clamp(model.g_s(yq + noise), 0, 1))
    return torch.cat(samples, dim=0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n_images", type=int, default=N_IMAGES)
    ap.add_argument("--qualities", type=int, nargs="+", default=QUALITIES)
    ap.add_argument("--tau", type=float, nargs="+", default=TAU_GRID)
    ap.add_argument("--n_samples", type=int, default=N_SAMPLES)
    ap.add_argument("--out", type=str, default=str(OUT_DIR / "voc_seg.csv"))
    ap.add_argument("--smoke", action="store_true",
                    help="small run to test the pipeline")
    args = ap.parse_args()

    if args.smoke:
        args.n_images, args.qualities, args.tau, args.n_samples = 4, [4], [0.0, 0.2, 0.8], 4

    print(f"Device: {DEVICE}, qualities={args.qualities}, tau={args.tau}, "
          f"n_samples={args.n_samples}, n_images={args.n_images}")

    print(f"Loading VOC val (download if missing) into {DATA_ROOT}")
    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="val", download=True)
    rng = np.random.default_rng(0)
    indices = rng.choice(len(voc), size=min(args.n_images, len(voc)), replace=False)
    indices.sort()
    voc_subset = Subset(voc, indices.tolist())
    print(f"  using {len(voc_subset)} images")

    print("Loading DeepLabV3-ResNet101 (segmentation)")
    seg_weights = DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    seg_model = deeplabv3_resnet101(weights=seg_weights).eval().to(DEVICE)

    print("Loading LPIPS-VGG")
    lpips_fn = lpips.LPIPS(net="vgg", verbose=False).eval().to(DEVICE)

    csv_path = Path(args.out)
    fieldnames = ["image_id", "quality", "bpp", "tau", "sample_idx",
                  "D", "U_image", "P", "mIoU"]

    csv_file = csv_path.open("w", newline="")
    writer = csv.DictWriter(csv_file, fieldnames=fieldnames)
    writer.writeheader()

    for q in args.qualities:
        print(f"\nquality {q}")
        codec = bmshj2018_factorized(quality=q, pretrained=True).eval().to(DEVICE)

        for i_img, (img_pil, target_pil) in enumerate(voc_subset):
            img_pil = img_pil.convert("RGB").resize((RESIZE, RESIZE), Image.BILINEAR)
            x = TF.to_tensor(img_pil).unsqueeze(0).to(DEVICE)
            target = voc_target_to_class(target_pil, RESIZE).to(DEVICE)

            with torch.no_grad():
                bpp = measure_bpp(codec, x)
                y = codec.g_a(x)
                yq = torch.round(y)

                for tau in args.tau:
                    samples = decode_samples(codec, yq, tau, args.n_samples)
                    # U: per-pixel variance averaged over channels and pixels
                    if tau > 0:
                        U_image = samples.var(dim=0, unbiased=False).mean().item()
                    else:
                        U_image = 0.0

                    # per-sample metrics
                    for k in range(samples.shape[0]):
                        xhat = samples[k:k+1]
                        D    = ((x - xhat) ** 2).mean().item()
                        # LPIPS expects [-1, 1] inputs
                        P    = lpips_fn(2*x - 1, 2*xhat - 1).item()
                        # segmentation expects ImageNet-normalised inputs
                        x_norm = (xhat - IMAGENET_MEAN) / IMAGENET_STD
                        logits = seg_model(x_norm)["out"]
                        pred   = logits.argmax(dim=1)[0]    # [H, W]
                        miou   = per_image_iou(pred, target)

                        writer.writerow(dict(
                            image_id=int(indices[i_img]), quality=q, bpp=float(bpp),
                            tau=float(tau), sample_idx=int(k),
                            D=float(D), U_image=float(U_image),
                            P=float(P), mIoU=float(miou),
                        ))
                    csv_file.flush()

            if (i_img + 1) % 5 == 0 or i_img == 0:
                print(f"  q={q}  img {i_img+1}/{len(voc_subset)}  bpp={bpp:.3f}",
                      flush=True)

        del codec
        torch.cuda.empty_cache()

    csv_file.close()
    print(f"\nSaved results to {csv_path}")


if __name__ == "__main__":
    main()
