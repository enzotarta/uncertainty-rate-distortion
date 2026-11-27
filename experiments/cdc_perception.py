"""Same gamma sweep as cdc_left_arm.py, also logging LPIPS (alex) for each decode.
The paper runs it on the LPIPS-trained CDC checkpoint. D and U are in [-1, 1] units.
"""

import argparse, json, os, sys, time
import numpy as np
import torch, torchvision
import lpips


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
    diffusion.to(device); diffusion.eval()
    return diffusion


def load_image(path, device, multiple_of=64):
    img = torchvision.io.read_image(path).float() / 255.0
    _, H, W = img.shape
    H2 = (H // multiple_of) * multiple_of
    W2 = (W // multiple_of) * multiple_of
    img = img[:, :H2, :W2]
    return (img.unsqueeze(0).to(device) * 2.0 - 1.0)


@torch.no_grad()
def encode_once(diffusion, x):
    ctx = diffusion.context_fn(x)
    return ctx["output"], ctx["bpp"].mean().item()


@torch.no_grad()
def decode_with_init(diffusion, x_shape, context, sample_steps, gamma, seed, device):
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
    # LPIPS runs on the CPU.
    perceptual = lpips.LPIPS(net="alex").cpu().eval()
    print("[lpips] alex loaded (cpu)", flush=True)

    gammas = [float(g) for g in args.gammas.split(",")]
    img_files = sorted([f for f in os.listdir(args.kodak)
                        if f.endswith(".png") or f.endswith(".jpg")])
    if args.max_imgs:
        img_files = img_files[: args.max_imgs]

    rows = []
    for img_idx, fn in enumerate(img_files):
        x = load_image(os.path.join(args.kodak, fn), device)
        H, W = x.shape[-2:]
        ctx, bpp = encode_once(diffusion, x)
        x_var = float(((x - x.mean()) ** 2).mean().item())
        print(f"[img {img_idx+1}/{len(img_files)}] {fn} {H}x{W} bpp={bpp:.4f}", flush=True)

        for gamma in gammas:
            samples = []
            mses, lpips_vals = [], []
            t0 = time.time()
            for k in range(args.K):
                seed = 1000 * img_idx + 100 * int(round(gamma * 100)) + k
                xh = decode_with_init(diffusion, x.shape, ctx, args.steps, gamma, seed, device)
                samples.append(xh)
                mses.append(float(((xh - x) ** 2).mean().item()))
                lpips_vals.append(float(perceptual(xh.cpu(), x.cpu()).item()))
            S = torch.stack(samples, dim=0)  # [K,1,3,H,W]
            D = float(np.mean(mses))
            P = float(np.mean(lpips_vals))
            U = float(S.var(dim=0, unbiased=False).mean().item())
            elapsed = time.time() - t0
            rows.append(dict(image=fn, gamma=gamma, R_bpp=bpp,
                             D_mse=D, P_lpips=P, U=U, sigma2=x_var,
                             K=args.K, steps=args.steps, secs=elapsed))
            print(f"  gamma={gamma:.2f}  D={D:.5f}  P={P:.4f}  U={U:.5f}  ({elapsed:.1f}s)", flush=True)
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
    parser.add_argument("--cdc_xparam_dir", required=True)
    args = parser.parse_args()
    sys.path.insert(0, args.cdc_xparam_dir)
    run(args)
