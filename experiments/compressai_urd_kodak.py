"""bmshj2018 on Kodak with Gaussian noise of std tau added to the quantised latents before
decoding (50 draws per image for each tau > 0, one deterministic decode at tau = 0). Plots PSNR
against U, and the measured (U, D) points against the Gaussian bowl with
sigma_eff^2 = D_det * 2^(2R). Figures go to ../figures and the per-quality results to
../data/downstream_results/kodak_results.pkl.
"""

import pickle
import numpy as np
import torch
import torchvision.transforms.functional as TF
from pathlib import Path
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker

from compressai.zoo import bmshj2018_factorized
import plot_style
plot_style.apply()

HERE   = Path(__file__).parent
KODAK  = HERE.parent / "data" / "kodak"
OUT    = HERE.parent / "figures"
OUT.mkdir(parents=True, exist_ok=True)

DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"
QUALITY_LEVELS = [1, 2, 3, 4, 5, 6]
N_SAMPLES      = 50    # stochastic reconstructions per (image, tau)
N_BOOTSTRAP    = 1000  # bootstrap resamples for 95% CI
TAU_GRID       = np.array([0.0, 0.02, 0.05, 0.10, 0.20, 0.40, 0.80, 1.60])

COLORS  = [plot_style.PALETTE["blue"], plot_style.PALETTE["orange"], plot_style.PALETTE["green"], plot_style.PALETTE["red"], plot_style.PALETTE["purple"], plot_style.PALETTE["brown"]]


def load_kodak():
    imgs = []
    for p in sorted(KODAK.glob("kodim*.png")):
        img = Image.open(p).convert("RGB")
        t   = TF.to_tensor(img).unsqueeze(0)   # 1x3xHxW in [0,1]
        imgs.append(t)
    assert len(imgs) == 24, f"Expected 24 Kodak images, found {len(imgs)}"
    return imgs


def measure_bpp(model, x):
    """Bits per pixel of image x (a 1xCxHxW tensor)."""
    H, W = x.shape[-2], x.shape[-1]
    with torch.no_grad():
        out = model.compress(x)
    bits = sum(len(s[0]) * 8 for s in out["strings"])
    return bits / (H * W)


def urd_surface(R, U, sigma_eff):
    """D*(R, U) = (sigma_eff - sqrt(U (2^(2R) - 1)))^2 + U."""
    s = 2.0 ** (2 * R)
    inner = np.maximum(U * (s - 1), 0.0)
    return (sigma_eff - np.sqrt(inner)) ** 2 + U


def U_star(R, sigma_eff):
    s = 2.0 ** (2 * R)
    return sigma_eff ** 2 * (s - 1) / s ** 2


def bootstrap_ci(arr, n=N_BOOTSTRAP, alpha=0.05):
    """Return (mean, lower, upper) 95% CI via percentile bootstrap."""
    arr  = np.asarray(arr)
    means = np.array([arr[np.random.randint(0, len(arr), len(arr))].mean()
                      for _ in range(n)])
    lo, hi = np.percentile(means, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return arr.mean(), lo, hi


def run_quality(q, images):
    """Mean bpp R and, for each tau, mean D and U over Kodak with 95% bootstrap CIs."""
    model = bmshj2018_factorized(quality=q, pretrained=True).to(DEVICE).eval()

    # collect per-image (bpp, per-tau D, per-tau U)
    bpps   = []
    D_imgs = np.zeros((len(images), len(TAU_GRID)))   # images x taus
    U_imgs = np.zeros((len(images), len(TAU_GRID)))

    for i_img, x in enumerate(images):
        x = x.to(DEVICE)

        bpps.append(measure_bpp(model, x))

        with torch.no_grad():
            y  = model.g_a(x)               # continuous latents
            yq = torch.round(y)             # quantised latents (fixed bitstream)

        # stochastic reconstructions per tau
        x_np = x.squeeze(0).permute(1, 2, 0).cpu().numpy()   # HxWxC

        for i_tau, tau in enumerate(TAU_GRID):
            if tau == 0.0:
                with torch.no_grad():
                    xhat = torch.clamp(model.g_s(yq), 0.0, 1.0)
                xhat_np = xhat.squeeze(0).permute(1, 2, 0).cpu().numpy()
                D_imgs[i_img, i_tau] = np.mean((x_np - xhat_np) ** 2)
                U_imgs[i_img, i_tau] = 0.0
            else:
                samples = []
                with torch.no_grad():
                    for _ in range(N_SAMPLES):
                        noise   = torch.randn_like(yq) * tau
                        xhat_s  = torch.clamp(model.g_s(yq + noise), 0.0, 1.0)
                        samples.append(xhat_s.squeeze(0).permute(1, 2, 0)
                                       .cpu().numpy())
                samples = np.stack(samples, axis=0)   # NxHxWxC
                D_imgs[i_img, i_tau] = np.mean((x_np - samples) ** 2)
                U_imgs[i_img, i_tau] = np.mean(np.var(samples, axis=0))

        print(f"  q={q}  img {i_img+1:02d}/24  bpp={bpps[-1]:.3f}", flush=True)

    R_mean = float(np.mean(bpps))
    D_mean = D_imgs.mean(axis=0)
    U_mean = U_imgs.mean(axis=0)

    D_ci = np.array([bootstrap_ci(D_imgs[:, t])[1:] for t in range(len(TAU_GRID))])
    U_ci = np.array([bootstrap_ci(U_imgs[:, t])[1:] for t in range(len(TAU_GRID))])

    return dict(R=R_mean, tau=TAU_GRID, D=D_mean, U=U_mean, D_ci=D_ci, U_ci=U_ci)


def plot_psnr_uncertainty(results):
    """PSNR against U for each quality level."""
    fig, ax = plt.subplots(figsize=(6.0, 4.2))

    for (q, res), col in zip(results.items(), COLORS):
        R      = res["R"]
        D      = res["D"]
        U      = res["U"]
        D_ci   = res["D_ci"]

        # empirical curve
        psnr     = 10 * np.log10(1.0 / np.maximum(D, 1e-10))
        psnr_lo  = 10 * np.log10(1.0 / np.maximum(D_ci[:, 1], 1e-10))
        psnr_hi  = 10 * np.log10(1.0 / np.maximum(D_ci[:, 0], 1e-10))

        ax.plot(U, psnr, color=col, lw=1.8,
                label=f"q={q}  (R={R:.2f} bpp)")
        ax.fill_between(U, psnr_lo, psnr_hi, color=col, alpha=0.15)

        # theoretical URD minimum (vertical dotted line)
        D_det      = float(D[0])
        sigma_eff  = np.sqrt(D_det * 2 ** (2 * R))
        us         = U_star(R, sigma_eff)
        psnr_star  = 10 * np.log10(1.0 / max(D_det, 1e-10))
        ax.axvline(us, color=col, lw=0.7, ls=":", alpha=0.6)
        ax.plot(us, psnr_star, "o", color=col, ms=5.5, zorder=5)

    ax.set_xlabel(r"Predictive uncertainty $U$  (mean pixel variance)")
    ax.set_ylabel("PSNR of the mean MSE (dB)")
    ax.set_title("URD trade-off: CompressAI (bmshj2018) on Kodak")
    ax.legend(fontsize=8.5, loc="upper right", framealpha=0.9)
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)

    plt.tight_layout()
    p = OUT / "psnr_uncertainty_curve.pdf"
    fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {p}")


def plot_urd_with_theory(results):
    """D vs U empirical curves and the bowl with sigma_eff^2 = D_det * 2^(2R), per quality."""
    fig, ax = plt.subplots(figsize=(6.5, 4.5))

    for (q, res), col in zip(results.items(), COLORS):
        R     = res["R"]
        D     = res["D"]
        U     = res["U"]
        D_ci  = res["D_ci"]

        D_det     = float(D[0])
        sigma_eff = np.sqrt(D_det * 2 ** (2 * R))
        us        = U_star(R, sigma_eff)

        # empirical
        ax.plot(U, D, color=col, lw=1.8, label=f"q={q} (R={R:.2f} bpp)")
        ax.fill_between(U, D_ci[:, 0], D_ci[:, 1], color=col, alpha=0.15)

        # theoretical (extended beyond measured U range)
        U_max_th = sigma_eff ** 2 / max(2 ** (2 * R) - 1, 1e-6)
        U_th     = np.linspace(0, min(U_max_th * 0.98, U[-1] * 2.5), 400)
        D_th     = urd_surface(R, U_th, sigma_eff)
        ax.plot(U_th, D_th, color=col, lw=1.0, ls="--", alpha=0.7)

        # mark U*
        D_star = urd_surface(R, us, sigma_eff)
        ax.plot(us, D_star, "o", color=col, ms=5.5, zorder=6)

    # legend: empirical and theoretical
    from matplotlib.lines import Line2D
    handles = [
        Line2D([0], [0], color="k", lw=1.8, label="Empirical (CompressAI)"),
        Line2D([0], [0], color="k", lw=1.0, ls="--", alpha=0.7,
               label=r"Theory $D^{\!\star}(R,U)$"),
        Line2D([0], [0], marker="o", color="k", ls="none", ms=5.5,
               label=r"Theoretical $U^{\!\star}$"),
    ]
    leg1 = ax.legend(handles=handles, loc="upper left",
                     fontsize=8, framealpha=0.92)

    # quality-level legend
    q_handles = [Line2D([0], [0], color=c, lw=1.8,
                        label=f"q={q} (R={res['R']:.2f} bpp)")
                 for (q, res), c in zip(results.items(), COLORS)]
    ax.legend(handles=q_handles, loc="upper right", fontsize=8, framealpha=0.92)
    ax.add_artist(leg1)

    ax.set_xlabel(r"Predictive uncertainty $U$  (mean pixel variance)")
    ax.set_ylabel(r"Expected distortion $D$  (MSE, pixels in $[0,1]$)")
    ax.set_title(r"Empirical URD curves vs $D^{\!\star}(R,U)$, Kodak, 95% CI")
    ax.xaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.yaxis.set_minor_locator(ticker.AutoMinorLocator())
    ax.grid(True, which="major", alpha=0.3)
    ax.grid(True, which="minor", alpha=0.12)

    plt.tight_layout()
    p = OUT / "urd_kodak_empirical.pdf"
    fig.savefig(p, bbox_inches="tight", dpi=300)
    plt.close(fig)
    print(f"Saved {p}")


def main():
    torch.manual_seed(0)
    np.random.seed(0)

    print("Loading Kodak images")
    images = load_kodak()
    print(f"  {len(images)} images loaded.")

    results = {}
    for q in QUALITY_LEVELS:
        print(f"\nQuality level {q}")
        results[q] = run_quality(q, images)
        r = results[q]
        print(f"  R={r['R']:.3f} bpp  "
              f"D_det={r['D'][0]:.5f}  "
              f"PSNR_det={10*np.log10(1/max(r['D'][0],1e-10)):.2f} dB")

    res_path = HERE.parent / "data" / "downstream_results" / "kodak_results.pkl"
    with open(res_path, "wb") as f:
        pickle.dump(results, f)
    print(f"Saved {res_path}")

    print("\nPlotting")
    plot_psnr_uncertainty(results)
    plot_urd_with_theory(results)
    print("Done.")


if __name__ == "__main__":
    main()
