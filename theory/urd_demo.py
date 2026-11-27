import numpy as np
import matplotlib.pyplot as plt

sigma = 1.0
N = 200_000
R = 1.0


def D_star(R, U):
    a = sigma - np.sqrt(np.maximum(0, U * (2 ** (2 * R) - 1)))
    return np.where(U * (2 ** (2 * R) - 1) > sigma ** 2, U, a ** 2 + U)


def U_star(R):
    return sigma ** 2 * (2 ** (2 * R) - 1) / 2 ** (4 * R)


def simulate(R=R, U_grid=np.logspace(-3, 0, 12), N=N, seed=0):
    """Monte Carlo (U, D) of four channels X_hat = m(X) + Z, Z ~ N(0, U): linear with the
    gain that gives rate R, tanh and cubic means rescaled to the same V_M = U (2^{2R} - 1),
    and the 1-bit Lloyd-Max quantiser."""
    rng = np.random.RandomState(seed)
    X = rng.randn(N) * sigma
    results = {'linear': [], 'tanh': [], 'cubic': [], 'lloyd_max': []}

    for U in U_grid:
        alpha = np.sqrt(U * (2 ** (2 * R) - 1)) / sigma
        Xhat = alpha * X + np.sqrt(U) * rng.randn(N)
        results['linear'].append((U, ((X - Xhat) ** 2).mean()))

    shape_tanh = np.tanh(X)
    shape_cubic = 0.5 * X + 0.1 * X ** 3
    norm_tanh = np.sqrt((shape_tanh ** 2).mean())
    norm_cubic = np.sqrt((shape_cubic ** 2).mean())

    for U in U_grid:
        target_V = U * (2 ** (2 * R) - 1)
        Z = np.sqrt(U) * rng.randn(N)
        m_tanh = (np.sqrt(target_V) / norm_tanh) * shape_tanh
        m_cubic = (np.sqrt(target_V) / norm_cubic) * shape_cubic
        results['tanh'].append((U, ((X - m_tanh - Z) ** 2).mean()))
        results['cubic'].append((U, ((X - m_cubic - Z) ** 2).mean()))

    c_lm = sigma * np.sqrt(2 / np.pi)
    m_lm = np.where(X >= 0, c_lm, -c_lm)
    for U in U_grid:
        Z = np.sqrt(U) * rng.randn(N)
        results['lloyd_max'].append((U, ((X - m_lm - Z) ** 2).mean()))

    return {k: np.array(v) for k, v in results.items()}


styles = [
    ('linear',     'o', 'C0', 'linear (equality in Th. 1)'),
    ('tanh',       's', 'C1', r'$\tanh$, V$_M$ matched (above bowl, Th. 3)'),
    ('cubic',      'D', 'C3', 'cubic, V$_M$ matched (above bowl, Th. 3)'),
    ('lloyd_max',  '^', 'C2', 'K=2 Lloyd-Max (below on left arm, Th. 2)'),
]


def plot(results, R=R, labels=None):
    U_curve = np.logspace(-3.2, 0.2, 300)
    plt.figure(figsize=(6.4, 4.6))
    for R_ in [0.5, 1.0, 2.0]:
        main = R_ == R
        plt.plot(U_curve, D_star(R_, U_curve), 'k-',
                 alpha=0.9 if main else 0.25, lw=1.6,
                 label=rf'$D^\star(R={R_})$' if main else None)
    plt.axvline(U_star(R), color='gray', ls=':', alpha=0.6)
    plt.text(U_star(R) * 1.1, 0.05, r'$U^\star$', color='gray', fontsize=10)

    for key, mk, c, lbl in styles:
        pts = results[key]
        plt.scatter(pts[:, 0], pts[:, 1], marker=mk, color=c, s=34, alpha=0.85,
                    label=(labels or {}).get(key, lbl), edgecolor='white', linewidth=0.4)

    plt.xscale('log')
    plt.xlabel(r'predictive uncertainty $U$')
    plt.ylabel(r'distortion $D$')
    plt.title(rf'URD bowl, Gaussian source ($R={R}$ bit, $\sigma^2={sigma**2}$)')
    plt.legend(loc='upper left', fontsize=8)
    plt.ylim(0, 1.05)
    plt.grid(alpha=0.3)
    plt.tight_layout()


if __name__ == '__main__':
    results = simulate()
    plot(results)
    plt.savefig('urd_demo.pdf')
    print('saved urd_demo.pdf')

    print()
    print('points on or above the bowl, whole U grid:')
    for key, _, _, _ in styles:
        pts = results[key]
        above = int((pts[:, 1] >= D_star(R, pts[:, 0]) - 5e-3).sum())
        print(f'  {key:11s}  {above}/{len(pts)}')

    print()
    print('points with U >= U* (right arm, where the bound holds for every channel):')
    for key, _, _, _ in styles:
        pts = results[key]
        right = pts[pts[:, 0] >= U_star(R)]
        above = int((right[:, 1] >= D_star(R, right[:, 0]) - 5e-3).sum())
        print(f'  {key:11s}  {above}/{len(right)}')
