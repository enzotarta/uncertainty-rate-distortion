import torch
import numpy as np
import matplotlib.pyplot as plt
from diffusers import DDIMScheduler, UNet2DModel

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"device: {device}")

m = UNet2DModel.from_pretrained("google/ddpm-cifar10-32").to(device).eval()
sched = DDIMScheduler.from_pretrained("google/ddpm-cifar10-32")
sched.set_timesteps(50)

N = 3
K = 4
gammas = np.linspace(0.0, 2.0, 9)


def reverse(x_init):
    img = x_init
    with torch.no_grad():
        for t in sched.timesteps:
            img = sched.step(m(img, t).sample, t, img, eta=0.0).prev_sample
    return img.clamp(-1, 1)

torch.manual_seed(42)
x_init_src = torch.randn(N, 3, 32, 32, device=device)
sources = reverse(x_init_src)
print(f"generated {N} sources")


results = []
for gamma in gammas:
    Ds, Us = [], []
    for i in range(N):
        recons = []
        for k in range(K):
            torch.manual_seed(int(i * 1000 + k * 17 + gamma * 10000))
            extra = torch.randn(1, 3, 32, 32, device=device)
            x_init = x_init_src[i:i+1] + gamma * extra
            recons.append(reverse(x_init).squeeze(0))
        recons = torch.stack(recons)
        Ds.append(((recons - sources[i:i+1]) ** 2).mean().item())
        Us.append(recons.var(dim=0).mean().item())
    D, U = float(np.mean(Ds)), float(np.mean(Us))
    print(f"  gamma={gamma:.2f}  D={D:.4f}  U={U:.4f}")
    results.append((gamma, U, D))


arr = np.array(results)
gs, Us, Ds = arr[:, 0], arr[:, 1], arr[:, 2]

fig, ax1 = plt.subplots(figsize=(6.6, 4.2))
l1, = ax1.plot(gs, Ds, 'o-', color='C0', lw=1.6, label=r'$D$ (MSE to source)')
ax1.set_xlabel(r'init-noise scale $\gamma$')
ax1.set_ylabel(r'distortion $D$', color='C0')
ax1.tick_params(axis='y', labelcolor='C0')
ax1.grid(alpha=0.3)

ax2 = ax1.twinx()
l2, = ax2.plot(gs, Us, 's--', color='C3', lw=1.6, label=r'$U$ (per-pixel variance)')
ax2.set_ylabel(r'predictive uncertainty $U$', color='C3')
ax2.tick_params(axis='y', labelcolor='C3')

ax1.set_title(rf'URD axis on CIFAR-10 DDPM (N={N} sources, K={K} samples)')
ax1.legend(handles=[l1, l2], loc='upper left', fontsize=9)
plt.tight_layout()
plt.savefig('urd_diffusion.pdf')
print('saved urd_diffusion.pdf')


print()
print('axis summary:')
print(f'  gamma=0  (deterministic): D={Ds[0]:.4f}  U={Us[0]:.4f}')
i_one = int(np.argmin(np.abs(gs - 1.0)))
print(f'  gamma=1:                  D={Ds[i_one]:.4f}  U={Us[i_one]:.4f}')
print(f'  gamma=2:                  D={Ds[-1]:.4f}  U={Us[-1]:.4f}')
print(f'  U peak: {Us.max():.4f} at gamma={gs[np.argmax(Us)]:.2f}')
