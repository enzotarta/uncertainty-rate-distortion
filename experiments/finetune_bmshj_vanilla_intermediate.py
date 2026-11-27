"""Plain MSE fine-tune of bmshj2018 at a lambda between two CompressAI quality
levels. These extra vanilla points make the bpp-matched comparison with the
Phi-aware codecs less dependent on interpolation.

python finetune_bmshj_vanilla_intermediate.py --init_quality 4 --lmbda LAMBDA \\
    --out ../data/codec_finetune/bmshj_vanilla_q4.5.pth
"""
import argparse
import math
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

HERE = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_ROOT = HERE.parent / "data" / "codec_finetune"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")


class VOCImageDataset(Dataset):
    def __init__(self, voc, crop=256, src_res=512):
        self.voc = voc
        self.crop = crop
        self.src_res = src_res

    def __len__(self):
        return len(self.voc)

    def __getitem__(self, idx):
        img_pil, _ = self.voc[idx]
        img_pil = img_pil.convert("RGB").resize((self.src_res, self.src_res), Image.BILINEAR)
        x = TF.to_tensor(img_pil)
        c = self.crop
        H, W = x.shape[-2:]
        if H > c:
            i = random.randint(0, H - c)
            j = random.randint(0, W - c)
            x = x[:, i:i+c, j:j+c]
        if random.random() < 0.5:
            x = torch.flip(x, dims=[-1])
        return x


class RDLoss(nn.Module):
    def __init__(self, lmbda):
        super().__init__()
        self.lmbda = lmbda

    def forward(self, out, target):
        N, _, H, W = target.shape
        num_pix = N * H * W
        bpp = sum(
            torch.log(l).sum() / (-math.log(2) * num_pix)
            for l in out["likelihoods"].values()
        )
        mse = ((out["x_hat"] - target) ** 2).mean()
        loss = self.lmbda * 255.0 ** 2 * mse + bpp
        return {"loss": loss, "bpp": bpp, "mse": mse}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init_quality", type=int, required=True,
                     help="nearest lower pretrained quality to initialise from")
    ap.add_argument("--lmbda", type=float, required=True,
                     help="target MSE lambda (intermediate value between two preset qualities)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_aux", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012", image_set="train", download=False)
    ds = VOCImageDataset(voc)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                     num_workers=2, pin_memory=True, drop_last=True)
    print(f"Train: {len(ds)} images, {len(dl)} batches/epoch", flush=True)

    model = bmshj2018_factorized(quality=args.init_quality, pretrained=True).to(DEVICE)
    model.train()

    aux_params = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    main_params = [p for n, p in model.named_parameters() if not n.endswith(".quantiles")]
    opt = torch.optim.Adam(main_params, lr=args.lr)
    opt_aux = torch.optim.Adam(aux_params, lr=args.lr_aux)

    crit = RDLoss(args.lmbda)
    print(f"init_quality={args.init_quality} target_lambda={args.lmbda}", flush=True)

    for ep in range(args.epochs):
        agg = {"loss": 0, "bpp": 0, "mse": 0, "n": 0}
        for x in dl:
            x = x.to(DEVICE, non_blocking=True)
            opt.zero_grad(); opt_aux.zero_grad()
            out = model(x)
            res = crit(out, x)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(main_params, args.clip)
            opt.step()
            aux_loss = model.aux_loss()
            aux_loss.backward()
            opt_aux.step()
            for k in ("loss", "bpp", "mse"):
                agg[k] += res[k].item() * x.shape[0]
            agg["n"] += x.shape[0]
        n = agg["n"]
        print(f"epoch {ep+1}/{args.epochs}  loss={agg['loss']/n:.3f}  "
              f"bpp={agg['bpp']/n:.3f}  mse={agg['mse']/n:.4f}", flush=True)

    torch.save(model.state_dict(), args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
