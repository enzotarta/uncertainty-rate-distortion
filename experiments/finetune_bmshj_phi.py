"""Fine-tune bmshj2018, starting from the CompressAI weights, with a
saliency-weighted MSE:

  L = lambda * 255^2 * mean((1 + alpha * sal) * (x - x_hat)^2) + bpp

sal is the rembg saliency map from precompute_saliency_voctrain.py; alpha = 0
gives back the usual loss.

python finetune_bmshj_phi.py --quality 4 --alpha 2.0 --epochs 10 --batch 8 \\
    --sal_npz ../data/downstream_results/voc_saliency_rembg_train_512.npz \\
    --out ../data/codec_finetune/bmshj_q4_phi_a2.pth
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

HERE      = Path(__file__).parent
DATA_ROOT = HERE.parent / "data" / "voc"
OUT_ROOT  = HERE.parent / "data" / "codec_finetune"
OUT_ROOT.mkdir(parents=True, exist_ok=True)

DEVICE = torch.device("cuda:0")

# Lambda for bmshj2018-factorized-mse, by quality level (from CompressAI)
LAMBDA_MSE = {1: 0.0018, 2: 0.0035, 3: 0.0067, 4: 0.0130,
              5: 0.0250, 6: 0.0483, 7: 0.0932, 8: 0.18}


class VOCSaliencyDataset(Dataset):
    def __init__(self, voc, sal_npz, crop=256, src_res=512):
        self.voc = voc
        # Load all saliency maps into memory (NpzFile is not thread-safe)
        with np.load(sal_npz) as data:
            self.sal = {k: data[k].astype(np.float32) for k in data.files}
        self.keys = sorted(self.sal.keys(), key=int)
        self.crop = crop
        self.src_res = src_res

    def __len__(self):
        return len(self.keys)

    def __getitem__(self, idx):
        key = self.keys[idx]
        img_pil, _ = self.voc[int(key)]
        img_pil = img_pil.convert("RGB").resize(
            (self.src_res, self.src_res), Image.BILINEAR)
        x = TF.to_tensor(img_pil)                          # [3, H, W]
        sal = torch.from_numpy(self.sal[key]).unsqueeze(0) # [1, H, W]
        # Same random crop and horizontal flip for the image and its saliency map
        c = self.crop
        H, W = x.shape[-2:]
        if H > c:
            i = random.randint(0, H - c)
            j = random.randint(0, W - c)
            x = x[:, i:i+c, j:j+c]
            sal = sal[:, i:i+c, j:j+c]
        if random.random() < 0.5:
            x = torch.flip(x, dims=[-1])
            sal = torch.flip(sal, dims=[-1])
        return x, sal


class RDLossWeighted(nn.Module):
    def __init__(self, lmbda, alpha):
        super().__init__()
        self.lmbda = lmbda
        self.alpha = alpha

    def forward(self, out, target, mask):
        N, _, H, W = target.shape
        num_pix = N * H * W
        bpp = sum(
            torch.log(l).sum() / (-math.log(2) * num_pix)
            for l in out["likelihoods"].values()
        )
        sq = (out["x_hat"] - target) ** 2                  # [N, 3, H, W]
        w  = 1.0 + self.alpha * mask                       # [N, 1, H, W]
        mse_w = (sq * w).mean()
        mse   = sq.mean()
        loss = self.lmbda * 255.0 ** 2 * mse_w + bpp
        return {"loss": loss, "bpp": bpp, "mse": mse, "mse_w": mse_w}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--quality", type=int, default=4)
    ap.add_argument("--alpha", type=float, default=2.0)
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--lr_aux", type=float, default=1e-3)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--sal_npz", type=str, required=True)
    ap.add_argument("--out", type=str, required=True)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    torch.manual_seed(args.seed); np.random.seed(args.seed); random.seed(args.seed)

    voc = VOCSegmentation(root=str(DATA_ROOT), year="2012",
                          image_set="train", download=False)
    ds = VOCSaliencyDataset(voc, args.sal_npz)
    dl = DataLoader(ds, batch_size=args.batch, shuffle=True,
                    num_workers=2, pin_memory=True, drop_last=True)
    print(f"Train: {len(ds)} images, {len(dl)} batches/epoch", flush=True)

    model = bmshj2018_factorized(quality=args.quality, pretrained=True).to(DEVICE)
    model.train()

    aux_params = [p for n, p in model.named_parameters() if n.endswith(".quantiles")]
    main_params = [p for n, p in model.named_parameters() if not n.endswith(".quantiles")]
    opt     = torch.optim.Adam(main_params, lr=args.lr)
    opt_aux = torch.optim.Adam(aux_params,  lr=args.lr_aux)

    crit = RDLossWeighted(LAMBDA_MSE[args.quality], args.alpha)
    print(f"Quality {args.quality}, lambda={LAMBDA_MSE[args.quality]}, "
          f"alpha={args.alpha}", flush=True)

    for ep in range(args.epochs):
        agg = {"loss": 0, "bpp": 0, "mse": 0, "mse_w": 0, "n": 0}
        for x, m in dl:
            x = x.to(DEVICE, non_blocking=True)
            m = m.to(DEVICE, non_blocking=True)
            opt.zero_grad(); opt_aux.zero_grad()
            out  = model(x)
            res  = crit(out, x, m)
            res["loss"].backward()
            torch.nn.utils.clip_grad_norm_(main_params, args.clip)
            opt.step()
            aux_loss = model.aux_loss()
            aux_loss.backward()
            opt_aux.step()
            for k in ("loss","bpp","mse","mse_w"):
                agg[k] += res[k].item() * x.shape[0]
            agg["n"] += x.shape[0]
        n = agg["n"]
        print(f"epoch {ep+1}/{args.epochs}  "
              f"loss={agg['loss']/n:.3f}  bpp={agg['bpp']/n:.3f}  "
              f"mse={agg['mse']/n:.4f}  mse_w={agg['mse_w']/n:.4f}",
              flush=True)

    torch.save(model.state_dict(), args.out)
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
