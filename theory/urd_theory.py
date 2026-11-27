"""Gaussian-source routines (sigma^2 = 1 by default): the URD bowl, the Gaussian R-D-P function,
scalar quantisers of N(0, 1) and the bowl of a Laplacian source."""
import numpy as np
from scipy import integrate, optimize, special, stats

SIGMA = 1.0


def d_star(R, U, sigma=SIGMA):
    """Linear-Gaussian URD bowl, valid for U (2^{2R} - 1) <= sigma^2."""
    return (sigma - np.sqrt(U * (2 ** (2 * R) - 1))) ** 2 + U


def u_star(R, sigma=SIGMA):
    return sigma ** 2 * (2 ** (2 * R) - 1) / 2 ** (4 * R)


def u_perfect_perception(R, sigma=SIGMA):
    return sigma ** 2 * 2 ** (-2 * R)


def rdp_gaussian_w2(R, P, sigma=SIGMA):
    """Gaussian R-D-P function under squared error and W2^2 perception
    (Zhang et al., NeurIPS 2021), branch where the perception constraint binds."""
    s = sigma - np.sqrt(P)
    return sigma ** 2 + s ** 2 - 2 * sigma * s * np.sqrt(1 - 2 ** (-2 * R))


def rdp_coincidence_max_error(rates=(0.25, 0.5, 1.0, 2.0), n=200):
    """Largest |D_RDP - D*| over a grid of U in [U*, U_P=0] at each rate, with
    P = (sigma - sqrt(U) 2^R)^2 the W2^2 gap of the test channel."""
    err = 0.0
    for R in rates:
        for U in np.linspace(u_star(R), u_perfect_perception(R), n):
            P = (SIGMA - np.sqrt(U) * 2 ** R) ** 2
            err = max(err, abs(rdp_gaussian_w2(R, P) - d_star(R, U)))
    return err


def _cells(edges):
    """Probabilities and centroid distortion of a scalar quantiser on N(0, 1)."""
    probs, dist = [], 0.0
    for a, b in zip(edges[:-1], edges[1:]):
        p = stats.norm.cdf(b) - stats.norm.cdf(a)
        c = (stats.norm.pdf(a) - stats.norm.pdf(b)) / p
        probs.append(p)
        dist += integrate.quad(lambda x: (x - c) ** 2 * stats.norm.pdf(x), a, b)[0]
    return np.array(probs), dist


def best_three_level(max_bits=1.0):
    """Symmetric 3-level quantiser (thresholds +-t, centroid levels) with
    entropy <= max_bits that minimises distortion."""
    best = None
    for t in np.linspace(0.3, 1.5, 241):
        p, d = _cells(np.array([-np.inf, -t, t, np.inf]))
        h = -(p * np.log2(p)).sum()
        if h <= max_bits + 1e-9 and (best is None or d < best[1]):
            best = (t, d, h)
    return best


def lloyd_max(K, tol=1e-13):
    """Distortion of the K-level Lloyd-Max quantiser of N(0, 1), by Lloyd's algorithm."""
    levels = stats.norm.ppf((np.arange(K) + 0.5) / K)
    while True:
        t = np.concatenate([[-np.inf], (levels[1:] + levels[:-1]) / 2, [np.inf]])
        new = -np.diff(stats.norm.pdf(t)) / np.diff(stats.norm.cdf(t))
        if np.abs(new - levels).max() < tol:
            return 1 - (np.diff(stats.norm.cdf(t)) * new ** 2).sum()
        levels = new


def laplace_rate(alpha, U, sigma=SIGMA):
    """I(X; alpha X + Z) in bits for X ~ Laplace with variance sigma^2, Z ~ N(0, U), from the
    closed-form Laplace-Gaussian density, evaluated in log space."""
    c = alpha * sigma / np.sqrt(2)
    L = 40 * c + 12 * np.sqrt(U)
    y = np.linspace(-L, L, 400001)
    terms = [np.log(2) + special.log_ndtr(-(U / c - sg * y) / np.sqrt(U)) + U / (2 * c * c) - sg * y / c
             for sg in (1, -1)]
    logp = np.logaddexp(*terms) - np.log(4 * c)
    h = -integrate.trapezoid(np.exp(logp) * logp, y) / np.log(2)
    return h - 0.5 * np.log2(2 * np.pi * np.e * U)


def laplace_d_star(R, U, sigma=SIGMA):
    """Laplacian bowl in the additive-Gaussian-noise family."""
    if laplace_rate(1.0, U, sigma) <= R:
        return U
    a = optimize.brentq(lambda a: laplace_rate(a, U, sigma) - R, 1e-4, 1.0, xtol=1e-10)
    return (1 - a) ** 2 * sigma ** 2 + U


def laplace_max_gap(R, sigma=SIGMA, n=25):
    """Largest relative gap (D*_Gauss - D*_Lap) / D*_Lap over U: grid search, then a
    bounded refinement between the neighbours of the best grid point."""
    gap = lambda u: (d_star(R, u, sigma) - laplace_d_star(R, u, sigma)) / laplace_d_star(R, u, sigma)
    us = np.geomspace(u_star(R, sigma) / 30, min(sigma ** 2 / (2 ** (2 * R) - 1), 4 * u_star(R, sigma)), n)
    i = int(np.argmax([gap(u) for u in us]))
    r = optimize.minimize_scalar(lambda u: -gap(u), bounds=(us[max(i - 1, 0)], us[min(i + 1, n - 1)]),
                                 method="bounded", options={"xatol": 1e-5})
    return -r.fun
