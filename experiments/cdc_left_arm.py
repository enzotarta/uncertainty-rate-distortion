"""CDC on Kodak: sweep the scale gamma of the initial DDIM noise (eta=0, so gamma
is the only randomness at decode time) and log bpp, D = MSE and U = per-pixel
variance over K decodes.

python cdc_left_arm.py --ckpt CKPT --kodak KODAK_DIR --cdc_xparam_dir CDC_DIR \\
    --out cdc_results_aux00.json --steps 17 --K 4 --gammas 0,0.1,0.2,0.4,0.6,0.8,1.0,1.2,1.5
"""

import argparse, json, os, sys, time
import torch, torchvision

HERE = os.path.dirname(os.path.abspath(__file__))


def build_diffusion(ckpt_path, lpips_weight=0.0, device=0):
    from modules.denoising_diffusion import GaussianDiffusion
    from modules.unet import Unet
    from modules.compress_modules import ResnetCompressor
    from ema_pytorch import EMA

    denoise_model = Unet(
        dim=64, channels=3, context_channels=64,
        dim_mults=[1, 2, 3, 4, 5, 6],
        context_dim_mults=[1, 2, 3, 4],
        embd_type="01",
    )
    context_model = ResnetCompressor(
        dim=64, dim_mults=[1, 2, 3, 4],
        reverse_dim_mults=[4, 3, 2, 1],
        hyper_dims_mults=[4, 4, 4],
        channels=3, out_channels=64,
    )
    diffusion = GaussianDiffusion(
        denoise_fn=denoise_model, context_fn=context_model, ae_fn=None,
        num_timesteps=8193, loss_type="l2", lagrangian=0.0064,
        pred_mode="x", aux_loss_weight=lpips_weight, aux_loss_type="lpips",
        var_schedule="cosine", use_loss_weight=True, loss_weight_min=5,
        use_aux_loss_weight_schedule=False,
    )
    loaded = torch.load(ckpt_path, map_location="cpu")
    ema = EMA(diffusion, beta=0.999, update_every=10, power=0.75, update_after_step=100)
    ema.load_state_dict(loaded["ema"])
    diffusion = ema.ema_model
    diffusion.to(device)
    diffusion.eval()
    return diffusion


def load_image(path, device, multiple_of=64):
    """Load an image as a [1, 3, H, W] tensor in [-1, 1], with H and W cropped down to a multiple of multiple_of."""
    img = torchvision.io.read_image(path).float() / 255.0  # [3,H,W]
    _, H, W = img.shape
    H2 = (H // multiple_of) * multiple_of
    W2 = (W // multiple_of) * multiple_of
    img = img[:, :H2, :W2]
    return img.unsqueeze(0).to(device) * 2.0 - 1.0


@torch.no_grad()
def encode_once(diffusion, x):
    """Run context_fn once; returns (context, mean bpp as a float)."""
    ctx = diffusion.context_fn(x)
    return ctx["output"], ctx["bpp"].mean().item()


@torch.no_grad()
def decode_with_init(diffusion, x_shape, context, sample_steps, gamma, seed, device):
    """One DDIM decode (eta=0) with fresh init noise scaled by gamma."""
    g = torch.Generator(device=device).manual_seed(int(seed))
    init = torch.randn(x_shape, generator=g, device=device) * gamma
    diffusion.set_sample_schedule(sample_steps, device)
    out = diffusion.p_sample_loop(x_shape, context, clip_denoised=True, init=init, eta=0.0)
    return out.clamp(-1.0, 1.0)


def run(args):
    device = torch.device(f"cuda:{args.device}" if torch.cuda.is_available() else "cpu")
    print(f"[device] {device}", flush=True)

    diffusion = build_diffusion(args.ckpt, lpips_weight=args.lpips_weight, device=device)
    print("[model] loaded", flush=True)

    gammas = [float(g) for g in args.gammas.split(",")]
    img_files = sorted([f for f in os.listdir(args.kodak)
                        if f.endswith(".png") or f.endswith(".jpg")])
    if args.max_imgs:
        img_files = img_files[: args.max_imgs]

    rows = []
    for img_idx, fn in enumerate(img_files):
        x = load_image(os.path.join(args.kodak, fn), device)
        H, W = x.shape[-2:]
        # The rate depends only on the context, so each image is encoded once.
        ctx, bpp = encode_once(diffusion, x)
        x_var = float(((x - x.mean()) ** 2).mean().item())  # in [-1,1] units
        print(f"[img {img_idx+1}/{len(img_files)}] {fn} {H}x{W} bpp={bpp:.4f} sigma2={x_var:.4f}",
              flush=True)

        for gamma in gammas:
            samples = []
            t0 = time.time()
            for k in range(args.K):
                seed = 1000 * img_idx + 100 * int(round(gamma * 100)) + k
                xh = decode_with_init(diffusion, x.shape, ctx, args.steps, gamma, seed, device)
                samples.append(xh)
            S = torch.stack(samples, dim=0)  # [K,1,3,H,W]
            mse_each = ((S - x.unsqueeze(0)) ** 2).mean(dim=(1, 2, 3, 4))  # [K]
            D = float(mse_each.mean().item())
            # U = E_pixel[ Var_k(x_hat_k) ], computed in [-1,1] units.
            var_pix = S.var(dim=0, unbiased=False)  # [1,3,H,W]
            U = float(var_pix.mean().item())
            elapsed = time.time() - t0
            row = dict(image=fn, gamma=gamma, R_bpp=bpp, D_mse=D, U=U,
                       sigma2=x_var, K=args.K, steps=args.steps,
                       H=H, W=W, secs=elapsed)
            rows.append(row)
            print(f"  gamma={gamma:.2f}  D={D:.5f}  U={U:.5f}  ({elapsed:.1f}s)", flush=True)

        # Save after every image, so an interrupted run keeps what it has done.
        with open(args.out, "w") as f:
            f.write(json.dumps(rows) + "\n")

    print(f"[done] wrote {len(rows)} rows to {args.out}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--ckpt", required=True)
    parser.add_argument("--kodak", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=17)
    parser.add_argument("--K", type=int, default=4)
    parser.add_argument("--gammas", type=str,
                        default="0,0.1,0.2,0.4,0.6,0.8,1.0,1.2,1.5")
    parser.add_argument("--device", type=int, default=0)
    parser.add_argument("--lpips_weight", type=float, default=0.0)
    parser.add_argument("--max_imgs", type=int, default=0)
    parser.add_argument("--cdc_xparam_dir", required=True,
                        help="path to CDC xparam dir (contains modules/)")
    args = parser.parse_args()
    sys.path.insert(0, args.cdc_xparam_dir)   # makes the CDC modules package importable
    run(args)
