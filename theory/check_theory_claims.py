"""Numerical checks of the theory statements in the paper (Gaussian source, sigma^2 = 1).

    python theory/check_theory_claims.py
"""
import numpy as np

from urd_theory import (best_three_level, d_star, laplace_max_gap, lloyd_max, rdp_coincidence_max_error,
                        u_perfect_perception, u_star)


def main():
    print(f"R-D-P coincidence on [U*, U_P=0]: max error {rdp_coincidence_max_error():.1e}")
    for R in (0.5, 1, 2):
        print(f"R={R}: U*={u_star(R):.4f}, D*(R,U*)={d_star(R, u_star(R)):.4f} "
              f"(Shannon {2 ** (-2 * R):.4f}), U(P=0)={u_perfect_perception(R):.4f}")
    t, d, h = best_three_level()
    print(f"3-level quantiser, H<=1 bit: t={t:.2f}, D={d:.4f}, H={h:.3f} bits "
          f"(2-level Lloyd-Max D={lloyd_max(2):.4f})")
    for K in (2, 4, 8, 16, 32):
        d = lloyd_max(K)
        ratio = d / 2 ** (-2 * np.log2(K))
        print(f"Lloyd-Max K={K}: D={d:.4g}, D/D_Shannon={ratio:.2f} ({10 * np.log10(ratio):.2f} dB; "
              f"Panter-Dite limit {np.sqrt(3) * np.pi / 2:.2f})")
    for R in (0.25, 2.0):
        print(f"Laplacian source, R={R}: largest relative gap to the Gaussian envelope {100 * laplace_max_gap(R):.2f}%")


if __name__ == "__main__":
    main()
