"""Fine-tune bmshj2018 with a segmentation loss through a frozen DeepLabV3-R101:

  L = (1 - beta) * lambda * 255^2 * MSE + beta * lambda_task * CE(DL(x_hat), y) + bpp

beta = 0 is the usual loss. lambda_task defaults to lambda * 255^2; the runs in
the paper use 10.

python finetune_bmshj_taskaware.py --quality 2 --beta 0.5 --lambda_task 10 \\
    --epochs 10 --batch 4 --out ../data/codec_finetune/bmshj_q2_task_b05_lt10.pth
"""

import argparse
import math
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import VOCSegmentation
from torchvision.models.segmentation import (
    DeepLabV3_ResNet101_Weights, deeplabv3_resnet101,
)

from compressai.zoo import bmshj2018_factorized

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_ROOT  = HERE.parent / "data" / "codec_finetune"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")
IMAGENET_MEAN = torch.tensor([0.485, 0.456, 0.406], device=DEVICE).view(1, 3, 1, 1)
IMAGENET_STD  = torch.tensor([0.229, 0.224, 0.225], device=DEVICE).view(1, 3, 1, 1)

# Lambda for bmshj2018-factorized-mse, by quality level (from CompressAI)
LAMBDA_MSE = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130,
              5: 0.0250, 6: 0.0483, 7: 0.0932, 8: 0.18}


class VOCSegDataset(Dataset):
    """VOC train images and their segmentation masks, with the same random
    256x256 crop and horizontal flip applied to both."""

    def __init__(self, voc, crop=256, src_res=512):
        self.voc = voc
        self.crop = crop
        self.src_res = src_res

    def __len__(self):
        return len(self.voc)

    def __getitem__(self, idx):
        img_pil, target_pil = self.voc[idx]
        img_pil    = img_pil.convert("RGB").resize(
            (self.src_res, self.src_res), Image.BILINEAR)
        target_pil = target_pil.resize(
            (self.src_res, self.src_res), Image.NEAREST)
        x      = TF.to_tensor(img_pil)                         # [3, H, W]
        target = torch.from_numpy(np.array(target_pil, dtype=np.int64))  # [H, W]

        c = self.crop
        H, W = x.shape[-2:]
        if H > c:
            i = random.randint(0, H - c)
            j = random.randint(0, W - c)
            x      = x[:, i:i+c, j:j+c]
            target = target[i:i+c, j:j+c]
        if random.random() < 0.5:
            x      = torch.flip(x, dims=[-1])
            target = torch.flip(target, dims=[-1])
        return x, target


class RDLossTaskAware(nn.Module):
    def __init__(self, lmbda, beta, lambda_task=None):
        super().__init__()
        self.lmbda = lmbda
        self.beta  = beta
        # Default lambda_task = lambda * 255^2, the weight of the MSE term, so
        # beta alone sets the balance between MSE and cross-entropy.
        self.lambda_task = lambda_task if lambda_task is not None else lmbda * 255.0 ** 2

    def forward(self, out, target_img, target_seg, seg_logits):
        N, _, H, W = target_img.shape
        num_pix = N * H * W
        bpp = sum(
            torch.log(l).sum() / (-math.log(2) * num_pix)
            for l in out["likelihoods"].values()
        )
        sq  = (out["x_hat"] - target_img) ** 2
        mse = sq.mean()
        ce  = F.cross_entropy(seg_logits, target_seg, ignore_index=255)
        loss = ((1.0 - self.beta) * self.lmbda * 255.0 ** 2 * mse
                + self.beta * self.lambda_task * ce
                + bpp)
        return {"loss": loss, "bpp": bpp, "mse": mse, "ce": ce}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--beta", type=float, default=0.5,
                    help="0 = pure MSE, 1 = pure task-aware")
    ap.add_argument("--lambda_task", type=float, default=None,
                    help="Task-CE weight; defaults to lambda * 255^2")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_aux", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="train", download=False)
    ds = VOCSegDataset(voc)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=2, pin_memory=True, drop_last=True)
    print(f"Train: {len(ds)} images, {len(dl)} batches/epoch", flush=True)

    codec = bmshj2018_factorized(quality=args.quality, pretrained=True).to(DEVICE)
    codec.train()

    seg = deeplabv3_resnet101(
        weights=DeepLabV3_ResNet101_Weights.COCO_WITH_VOC_LABELS_V1
    ).to(DEVICE).eval()
    for p in seg.parameters():
        p.requires_grad_(False)

    aux_params  = [p for n, p in codec.named_parameters() if n.endswith(".quantiles")]
    main_params = [p for n, p in codec.named_parameters() if not n.endswith(".quantiles")]
    opt     = torch.optim.Adam(main_params, lr=args.lr)
    opt_aux = torch.optim.Adam(aux_params,  lr=args.lr_aux)

    crit = RDLossTaskAware(LAMBDA_MSE[args.quality], args.beta, args.lambda_task)
    print(f"Quality {args.quality}, lambda={LAMBDA_MSE[args.quality]}, "
          f"beta={args.beta}, lambda_task={crit.lambda_task:.2f}",
          flush=True)

    for ep in range(args.epochs):
        agg = {"loss": 0, "bpp": 0, "mse": 0, "ce": 0, "n": 0}
        for x, m in dl:
            x = x.to(DEVICE, non_blocking=True)
            m = m.to(DEVICE, non_blocking=True)
            opt.zero_grad(); opt_aux.zero_grad()
            out = codec(x)
            xhat = out["x_hat"]
            xhat_norm = (xhat - IMAGENET_MEAN) / IMAGENET_STD
            seg_logits = seg(xhat_norm)["out"]
            res = crit(out, x, m, seg_logits)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(main_params, args.clip)
            opt.step()
            aux_loss = codec.aux_loss()
            aux_loss.backward()
            opt_aux.step()
            for k in ("loss", "bpp", "mse", "ce"):
                agg[k] += res[k].item() * x.shape[0]
            agg["n"] += x.shape[0]
        n = agg["n"]
        print(f"epoch {ep+1}/{args.epochs}  "
              f"loss={agg['loss']/n:.3f}  bpp={agg['bpp']/n:.3f}  "
              f"mse={agg['mse']/n:.5f}  ce={agg['ce']/n:.4f}",
              flush=True)

    torch.save(codec.state_dict(), args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
