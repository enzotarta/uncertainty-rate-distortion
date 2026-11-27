"""Train a small variance head on top of a frozen bmshj2018 decoder. The head
predicts a per-position log-variance log U and is trained to minimise

  lambda_budget * (mean U - U_target)^2 + lambda_alloc * mean(fg * U)

U_target sets how much noise there is, lambda_alloc pushes it off the GT
foreground (0 = no preference). No samples are drawn during training;
eval_learnable_u.py decodes x_hat + sqrt(U) * eps. The codec is frozen, so bpp
and x_hat do not change.

python finetune_bmshj_learnable_u.py --quality 4 --u_target 0.05 --lambda_alloc 20 \\
    --epochs 5 --batch 8 --out ../data/codec_finetune/uhead_q4_ut0.05_la20.pth
"""

import argparse
import random
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torchvision.transforms.functional as TF
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision.datasets import VOCSegmentation

from compressai.zoo import bmshj2018_factorized

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_ROOT  = HERE.parent / "data" / "codec_finetune"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")


class VOCFgMaskDataset(Dataset):
    """Image + GT-foreground-mask pairs (VOC train split has segmentation masks)."""

    def __init__(self, voc, crop=256, src_res=512):
        self.voc = voc
        self.crop = crop
        self.src_res = src_res

    def __len__(self):
        return len(self.voc)

    def __getitem__(self, idx):
        img_pil, tgt_pil = self.voc[idx]
        img_pil = img_pil.convert("RGB").resize(
            (self.src_res, self.src_res), Image.BILINEAR)
        tgt_pil = tgt_pil.resize((self.src_res, self.src_res), Image.NEAREST)
        x = TF.to_tensor(img_pil)
        tgt = torch.from_numpy(np.array(tgt_pil, dtype=np.int64))
        mask = ((tgt > 0) & (tgt != 255)).float().unsqueeze(0)  # [1,H,W]

        c = self.crop
        H, W = x.shape[-2:]
        if H > c:
            i = random.randint(0, H - c)
            j = random.randint(0, W - c)
            x = x[:, i:i+c, j:j+c]
            mask = mask[:, i:i+c, j:j+c]
        if random.random() < 0.5:
            x = torch.flip(x, dims=[-1])
            mask = torch.flip(mask, dims=[-1])
        return x, mask


class VarianceHead(nn.Module):
    """Small convolutional head mapping x_hat to a per-position log-variance map of the same size."""

    def __init__(self, init_logvar=-9.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(3, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 3, padding=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.constant_(self.net[-1].bias, init_logvar)

    def forward(self, x_hat):
        return self.net(x_hat)  # [N,1,H,W] logvar


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--u_target", type=float, default=0.05,
                     help="target mean per-position variance (pixel scale [0,1])")
    ap.add_argument("--lambda_alloc", type=float, default=20.0,
                     help="0 = undirected ablation; >0 steers variance off the GT fg mask")
    ap.add_argument("--lambda_budget", type=float, default=200.0)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="train", download=False)
    ds = VOCFgMaskDataset(voc)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=2, pin_memory=True, drop_last=True)
    print(f"Train: {len(ds)} images, {len(dl)} batches/epoch", flush=True)

    codec = bmshj2018_factorized(quality=args.quality, pretrained=True).to(DEVICE)
    codec.eval()
    for p in codec.parameters():
        p.requires_grad_(False)

    head = VarianceHead().to(DEVICE)
    opt = torch.optim.Adam(head.parameters(), lr=args.lr)

    print(f"quality={args.quality} u_target={args.u_target} "
          f"lambda_alloc={args.lambda_alloc} lambda_budget={args.lambda_budget}",
          flush=True)

    for ep in range(args.epochs):
        agg = {"budget": 0.0, "alloc": 0.0, "u_mean": 0.0, "n": 0}
        for x, mask in dl:
            x = x.to(DEVICE, non_blocking=True)
            mask = mask.to(DEVICE, non_blocking=True)
            with torch.no_grad():
                out = codec(x)
                x_hat = out["x_hat"].clamp(0, 1)

            logvar = head(x_hat)
            U = torch.exp(logvar)              # per-position variance field
            u_mean = U.mean()

            budget_loss = (u_mean - args.u_target) ** 2
            alloc_loss  = (mask * U).mean()
            loss = args.lambda_budget * budget_loss + args.lambda_alloc * alloc_loss

            opt.zero_grad()
            loss.backward()
            opt.step()

            agg["budget"] += budget_loss.item() * x.shape[0]
            agg["alloc"]  += alloc_loss.item() * x.shape[0]
            agg["u_mean"] += u_mean.item() * x.shape[0]
            agg["n"] += x.shape[0]
        n = agg["n"]
        print(f"epoch {ep+1}/{args.epochs}  "
              f"budget_loss={agg['budget']/n:.6f}  alloc_loss={agg['alloc']/n:.6f}  "
              f"u_mean={agg['u_mean']/n:.5f}", flush=True)

    torch.save(head.state_dict(), args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
