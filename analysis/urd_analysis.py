"""Computations shared by the notebooks and verify_claims.py: loading the result files,
within-group statistics and the derived tables."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parent.parent
RES = ROOT / "data" / "downstream_results"


def load(name):
    for p in (RES / name, RES / (name + ".gz")):
        if p.exists():
            return pd.read_csv(p)
    raise FileNotFoundError(name)


def ordering(df, metric, pred, key=("image_id", "quality", "tau_base"), cost=False):
    """Fraction of (image, q, tau) triples where ranking the 3 patterns by
    pred (ascending) equals ranking them by metric (descending). With
    cost=True, metric is a cost and both are ranked descending, which is the
    tie-breaking convention of isolation_voc_clipblip_analyze.py. Returns the
    accuracy, the fraction of triples where pred gives the fixed order
    bg-only, uniform, fg-only, and the number of triples."""
    pm = df.groupby(list(key) + ["pattern"])[[metric, pred]].mean().reset_index()
    ok = tot = fixed = 0
    for _, g in pm.groupby(list(key)):
        if len(g) != 3:
            continue
        truth = tuple(g.sort_values(metric, ascending=False).pattern)
        order = tuple(g.sort_values(pred, ascending=not cost).pattern)
        ok += truth == order
        fixed += order == (("fg_only", "uniform", "bg_only") if cost else ("bg_only", "uniform", "fg_only"))
        tot += 1
    return ok / tot, fixed / tot, tot


def group_rs(df, metric, pred, key=("image_id", "quality", "tau_base")):
    """Pearson r between metric and pred within each group where both vary."""
    rs = []
    for _, g in df.groupby(list(key)):
        if g[metric].nunique() > 1 and g[pred].nunique() > 1:
            rs.append(stats.pearsonr(g[metric], g[pred])[0])
    return np.array(rs)


def within_group_r(df, metric, pred, key=("image_id", "quality", "tau_base")):
    return float(np.nanmedian(group_rs(df, metric, pred, key)))


def boot_median_ci(x, b=10000, seed=0):
    rng = np.random.default_rng(seed)
    return np.percentile(np.median(rng.choice(x, (b, len(x))), axis=1), [2.5, 97.5])


def interp_delta(df, codec, metric, vanilla_prefix):
    """Per-image difference between codec and the image's vanilla curve
    linearly interpolated at the codec's own bitrate; also returns the codec's mean bpp."""
    van = df[df.codec.str.startswith(vanilla_prefix)]
    ph = df[df.codec == codec]
    out = []
    for _, r in ph.iterrows():
        v = van[van.image_id == r.image_id].sort_values("bpp")
        out.append(r[metric] - np.interp(r.bpp, v.bpp.values, v[metric].values))
    return np.array(out), ph.bpp.mean()


def within_image_slopes():
    """Within-image OLS slope of mIoU on U for each (image, q) of voc_seg.csv, over all noise
    levels with the deterministic decode included, and whether it is significantly negative
    (one-sided p < 0.05)."""
    rows = []
    for (_, q), g in load("voc_seg.csv").groupby(["image_id", "quality"]):
        lr = stats.linregress(g.U_image, g.mIoU)
        rows.append((q, lr.slope, lr.slope < 0 and lr.pvalue / 2 < 0.05))
    return pd.DataFrame(rows, columns=["q", "slope", "sig"])


def miou_change():
    """mIoU of every noisy decode minus that of the deterministic decode of the same (image, q)."""
    d = load("voc_seg.csv")
    det = d[d.tau == 0][["image_id", "quality", "mIoU"]].rename(columns={"mIoU": "mIoU_det"})
    noisy = d[d.tau > 0].merge(det, on=["image_id", "quality"])
    return noisy.assign(dmIoU=noisy.mIoU - noisy.mIoU_det)


def segmentation_controls():
    """Two controls on voc_seg.csv (noisy decodes only, one generator with seed 0): the
    standardised regression of mIoU on D, P and U with bootstrap CIs, and the slope of mIoU
    on U within a 3x3 grid of D and P tertiles at each q (cells with at least 50 decodes),
    pooled with weights proportional to cell size."""
    d = load("voc_seg.csv").query("tau > 0")
    X = d[["D", "P", "U_image"]].values
    y = d.mIoU.values
    Xc, yc = (X - X.mean(0)) / X.std(0), (y - y.mean()) / y.std()
    rng = np.random.default_rng(0)
    beta = np.linalg.lstsq(Xc, yc, rcond=None)[0]
    boot = np.array([np.linalg.lstsq(Xc[i], yc[i], rcond=None)[0]
                     for i in (rng.integers(0, len(d), len(d)) for _ in range(1000))])
    reg = pd.DataFrame({"beta": beta, "lo": np.percentile(boot, 2.5, axis=0),
                        "hi": np.percentile(boot, 97.5, axis=0)}, index=["D", "P", "U"])
    cells = []
    for q, g in d.groupby("quality"):
        g = g.assign(D_bin=pd.qcut(g.D, 3, labels=False), P_bin=pd.qcut(g.P, 3, labels=False))
        for (db, pb), c in g.groupby(["D_bin", "P_bin"]):
            if len(c) < 50:
                continue
            u, m = c.U_image.values, c.mIoU.values
            bs = [stats.linregress(u[i], m[i]).slope for i in (rng.integers(0, len(c), len(c)) for _ in range(200))]
            cells.append((q, db, pb, len(c), stats.linregress(u, m).slope, *np.percentile(bs, [2.5, 97.5])))
    cells = pd.DataFrame(cells, columns=["q", "D_bin", "P_bin", "n", "slope", "lo", "hi"])
    s, w = cells.slope.values, cells.n.values / cells.n.sum()
    agg = [np.sum(s[i] * w[i] / w[i].sum()) for i in (rng.integers(0, len(s), len(s)) for _ in range(1000))]
    return reg, cells, (float(np.sum(s * w)), *np.percentile(agg, [2.5, 97.5]))


def phi_quartiles(v):
    """Median DL mIoU by Phi_fg quartile within each quartile of log scalar U."""
    v = v[v.U_image > 0].copy()
    v["U_bin"] = pd.qcut(np.log10(v.U_image), q=4, labels=["$U_1$ (low)", "$U_2$", "$U_3$", "$U_4$ (high)"])
    v["Phi_fg_q"] = v.groupby("U_bin", observed=False).Phi_fg.transform(
        lambda s: pd.qcut(s, q=4, labels=[1, 2, 3, 4], duplicates="drop"))
    return v.groupby(["U_bin", "Phi_fg_q"], observed=True).mIoU_dl.median().unstack()


CONTINUOUS_PATTERNS = ["bg_only", "partial_r0.25", "partial_r0.5", "partial_r0.75", "uniform", "fg_only"]


def continuous_table():
    """Mean DL mIoU, and mean pixel-space U divided by its bg-only value, per (q, tau) and pattern."""
    g = load("voc_isolation_continuous.csv").groupby(["quality", "tau_base", "pattern"])
    m = g.mIoU_dl.mean().unstack()[CONTINUOUS_PATTERNS]
    u = g.U_image.mean().unstack()[CONTINUOUS_PATTERNS]
    return m, u.div(u.bg_only, axis=0)


def variance_head():
    """Per-sample variance-head evaluations (U rescaled to the target), with the budget U_target,
    lambda_alloc and the foreground share of U; and the foreground pixel fraction per image."""
    v = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(RES / "learnable_u_eval_renorm_*.csv*")))])
    v["ut"] = v.tag.str.extract(r"ut([\d.]+)_")[0].astype(float)
    v["la"] = v.tag.str.extract(r"_la([\d.]+)_")[0].astype(float)
    v["share"] = v.phi_fg / v.u_mean
    return v, load("learnable_u_pfg.csv").set_index("image_idx").p_fg


def partial_r(x, y, z):
    """Pearson r (and p) between x and y after regressing both on z."""
    A = np.column_stack([np.ones(len(z)), z])
    res = lambda a: a - A @ np.linalg.lstsq(A, a, rcond=None)[0]
    return stats.pearsonr(res(np.asarray(x, float)), res(np.asarray(y, float)))


def phi_from_maps(u_npz, weights):
    """Integrate each per-pixel U map (key image__q__pattern__tau) against a
    per-image 120x120 weight map; one row per (image, q, pattern, tau)."""
    path = RES / u_npz
    if not path.exists():
        raise FileNotFoundError(u_npz)
    U = np.load(path)
    rows = []
    for k in U.files:
        img, q, pat, tau = k.split("__")
        rows.append((int(img), int(q), pat, round(float(tau), 3),
                     float((U[k].astype(np.float32) * weights[img]).sum())))
    return pd.DataFrame(rows, columns=["image_id", "quality", "pattern", "tau_base", "phi"])


def with_phi(df, phi):
    df = df.assign(tau_base=df.tau_base.round(3))
    return df.merge(phi, on=["image_id", "quality", "pattern", "tau_base"])
