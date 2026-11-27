"""Pixel-space Gaussian noise on the deterministic bmshj2018 reconstruction of the Kodak images.
D and U are measured before clipping, so D = D_det + sigma^2 in expectation; U is the variance
over the K noisy samples (normalised by K), which is (K-1)/K sigma^2 in expectation.

python kodak_pixel_noise.py --kodak KODAK_DIR --out ../data/downstream_results/kodak_pixel_noise.json
"""

import argparse, json
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from pathlib import Path
from compressai.zoo import bmshj2018_factorized


def measure_bpp(model, x):
    """Bits per pixel of the entropy-coded bitstream."""
    H, W = x.shape[-2], x.shape[-1]
    with torch.no_grad():
        out_c = model.compress(x)
    bits = sum(len(s[0]) * 8 for s in out_c["strings"])
    return bits / (H * W)


@torch.no_grad()
def run(args):
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    sigmas = [float(s) for s in args.sigmas.split(",")]
    qualities = [int(q) for q in args.qualities.split(",")]
    img_dir = Path(args.kodak)
    img_files = sorted(img_dir.glob("kodim*.png"))
    if args.max_imgs:
        img_files = img_files[: args.max_imgs]

    rows = []
    for q in qualities:
        model = bmshj2018_factorized(quality=q, pretrained=True).to(device).eval()
        print(f"[q={q}] model loaded", flush=True)

        for img_idx, fp in enumerate(img_files):
            x = TF.to_tensor(Image.open(fp).convert("RGB")).unsqueeze(0).to(device)  # [1,3,H,W] in [0,1]
            out = model(x)
            x_hat_det = out["x_hat"].clamp(0, 1)
            bpp = measure_bpp(model, x)
            D_det = float(((x_hat_det - x) ** 2).mean().item())
            x_var = float(((x - x.mean()) ** 2).mean().item())

            for sigma in sigmas:
                if sigma == 0.0:
                    K = 1
                    x_hat_k = x_hat_det.unsqueeze(0)  # [1,1,3,H,W]
                else:
                    K = args.K
                    g = torch.Generator(device=device).manual_seed(
                        1000 * img_idx + 100 * int(round(sigma * 1000)) + q
                    )
                    noise = torch.randn(
                        (K,) + tuple(x_hat_det.shape), generator=g, device=device
                    ) * sigma
                    x_hat_k = x_hat_det.unsqueeze(0) + noise
                D = float(((x_hat_k - x.unsqueeze(0)) ** 2).mean().item())
                if K == 1:
                    U = 0.0
                else:
                    U = float(x_hat_k.var(dim=0, unbiased=False).mean().item())
                rows.append(dict(
                    image=fp.name, q=q, sigma=sigma,
                    R_bpp=bpp, D_mse=D, U=U, D_det=D_det, x_var=x_var,
                    K=K,
                ))
            print(f"  [q={q} {fp.name}] R={bpp:.3f} D_det={D_det:.5f}", flush=True)

        # incremental save
        with open(args.out, "w") as f:
            f.write(json.dumps(rows))

    print(f"[done] wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--kodak", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--qualities", default="2,4,6")
    p.add_argument("--sigmas", default="0,0.005,0.01,0.02,0.04,0.08,0.16")
    p.add_argument("--K", type=int, default=20)
    p.add_argument("--device", type=int, default=0)
    p.add_argument("--max_imgs", type=int, default=0)
    args = p.parse_args()
    run(args)
