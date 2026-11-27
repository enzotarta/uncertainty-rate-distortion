"""Recompute the numbers reported in the paper and in the notebooks from the released result files.

Each claim is checked against the value stated in the paper or, for the experiments whose details
moved out of the paper's appendix, in the text of the notebooks. Claims whose result files are not part
of this release are listed as PENDING; claims whose inputs have not been downloaded with
scripts/fetch_assets.sh are reported as MISSING.

    python analysis/verify_claims.py            # all claims
    python analysis/verify_claims.py --only 4.2  # claims whose id starts with 4.2

Exit status is 1 if any claim fails. The computations shared with the notebooks are in
urd_analysis.py.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

from urd_analysis import (RES, boot_median_ci, continuous_table, group_rs, interp_delta, load, miou_change, ordering,
                          partial_r, phi_from_maps, phi_quartiles, segmentation_controls, variance_head, with_phi,
                          within_group_r, within_image_slopes)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "theory"))

CLAIMS = []


def claim(cid, where, text):
    def deco(fn):
        CLAIMS.append((cid, where, text, fn))
        return fn
    return deco


def close(got, want, tol):
    return abs(got - want) <= tol


# theory
@claim("3.2-a", "Sec. 2, 3.2, App. C", "URD bowl equals Gaussian R-D-P (W2) on [U*, U_P=0]")
def _():
    from urd_theory import rdp_coincidence_max_error
    err = rdp_coincidence_max_error()
    return err < 1e-12, f"max |D_RDP - D*| = {err:.1e}"


@claim("3.3-a", "App. A", "3-level quantiser with H<=1 bit has D=0.349 < D_LM(2)=0.363")
def _():
    from urd_theory import best_three_level
    t, d, h = best_three_level()
    return close(d, 0.349, 5e-4) and h <= 1 and close(t, 1.21, 0.01), f"t={t:.2f}, D={d:.4f}, H={h:.3f} bits"


@claim("3.3-b", "Sec. 3.3", "1-bit Lloyd-Max at R=1 lies 64% below the bowl as U goes to 0 (59% at U = 1e-3)")
def _():
    from urd_theory import d_star
    gap = lambda u: 1 - (1 - 2 / np.pi + u) / d_star(1.0, u)
    return close(gap(1e-3), .59, .005) and close(gap(0.0), .64, .005), f"{100 * gap(1e-3):.1f}% at U=1e-3, {100 * gap(0.0):.1f}% as U goes to 0"


@claim("3.4-a", "Sec. 3.4", "Laplacian source: largest relative gap to the Gaussian envelope over U is 0.2% at R=0.25, 26% at R=2")
def _():
    from urd_theory import laplace_max_gap
    g1, g2 = laplace_max_gap(0.25), laplace_max_gap(2.0)
    return close(g1, .002, .0006) and close(g2, .26, .005), f"{100 * g1:.2f}% at R=0.25, {100 * g2:.1f}% at R=2"


# Sec. 4.1


@claim("4.1-a", "Abstract, Sec. 4.1, Fig. 3", "89% of (image, q) slopes significantly negative (one-sided), 91/93/83% per rate")
def _():
    s = within_image_slopes()
    per_q = s.groupby("q").sig.mean()
    ok = close(s.sig.mean(), 0.89, 0.005) and all(close(per_q[q], w, .005) for q, w in [(2, .91), (4, .93), (6, .83)])
    return ok, f"pooled {s.sig.mean():.3f}; per q {per_q.round(3).to_dict()}"


@claim("4.1-b", "Sec. 4.1, Fig. 3", "median slopes -15.4 / -22.2 / -9.7; Wilcoxon p < 1e-65")
def _():
    s = within_image_slopes()
    med = s.groupby("q").slope.median()
    p = stats.wilcoxon(s.slope, alternative="less").pvalue
    ok = all(close(med[q], m, 0.05) for q, m in [(2, -15.4), (4, -22.2), (6, -9.7)]) and p < 1e-65
    return ok, f"medians {med.round(2).to_dict()}, p={p:.1e}"


@claim("4.1-c", "Sec. 4.1", "mean mIoU change at q=2 is -0.150, 95% bootstrap CI below zero")
def _():
    x = miou_change().query("quality == 2").dmIoU.values
    rng = np.random.default_rng(0)
    lo, hi = np.percentile([x[rng.integers(0, len(x), len(x))].mean() for _ in range(2000)], [2.5, 97.5])
    return close(x.mean(), -.150, .0006) and hi < 0, f"{x.mean():+.4f} [{lo:+.4f}, {hi:+.4f}]"


@claim("4.1-d", "Sec. 4.1", "the U effect is not separated from D: in mIoU ~ D + P + U the U coefficient is not negative, "
       "and within D x P bins the slope on U is not significant")
def _():
    reg, _, (s, lo, hi) = segmentation_controls()
    ok = reg.loc["U", "lo"] > 0 and reg.loc["D", "hi"] < 0 and lo < 0 < hi
    return ok, (f"beta_U {reg.loc['U', 'beta']:+.3f} [{reg.loc['U', 'lo']:+.3f}, {reg.loc['U', 'hi']:+.3f}], "
                f"beta_D {reg.loc['D', 'beta']:+.3f}; pooled within-bin slope {s:+.2f} [{lo:+.2f}, {hi:+.2f}]")


# Sec. 4.2
@claim("4.2-a", "Sec. 4.2, nb03 sec. 5", "ordering accuracy Phi_fg 54.6/50.3, scalar U 20.3/21.5 (DL/FCN)")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    a = {(m, p): ordering(v, m, p)[0] for m in ["mIoU_dl", "mIoU_fcn"] for p in ["Phi_fg", "U_image"]}
    want = {("mIoU_dl", "Phi_fg"): .546, ("mIoU_fcn", "Phi_fg"): .503,
            ("mIoU_dl", "U_image"): .203, ("mIoU_fcn", "U_image"): .215}
    return all(close(a[k], w, 0.0006) for k, w in want.items()), \
        ", ".join(f"{k[1]}/{k[0][5:]}={a[k]:.3f}" for k in want)


@claim("4.2-b", "Sec. 4.2", "gradient predictor Phi_grad ordering accuracy 32.6 / 33.4 (DL/FCN), each with its own gradient")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    dl = ordering(v, "mIoU_dl", "Phi_dl")[0]
    fcn = ordering(v, "mIoU_fcn", "Phi_fcn")[0]
    return close(dl, .326, .0006) and close(fcn, .334, .0006), f"DL {dl:.3f}, FCN {fcn:.3f}"


@claim("4.2-w", "Sec. 4.2, App. B", "gradient saliency on top of the foreground mask: ordering accuracy 54.7% vs 54.6% (DL)")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    both, fg = ordering(v, "mIoU_dl", "Phi_fg_dl")[0], ordering(v, "mIoU_dl", "Phi_fg")[0]
    return close(both, .547, .0006) and close(fg, .546, .0006), f"{both:.4f} vs {fg:.4f}"


@claim("4.2-c", "Sec. 4.2", "DL ordering accuracy per rate 55.4 / 55.4 / 52.9")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    acc = {q: ordering(v[v.quality == q], "mIoU_dl", "Phi_fg")[0] for q in [2, 4, 6]}
    return all(close(acc[q], w, .0006) for q, w in zip([2, 4, 6], [.554, .554, .529])), \
        str({q: round(a, 3) for q, a in acc.items()})


@claim("4.2-d", "Sec. 4.2", "median within-group r: Phi_fg -0.66/-0.61, scalar U -0.44/-0.39, Phi_grad -0.39/-0.39")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    got = {"fg_dl": within_group_r(v, "mIoU_dl", "Phi_fg"), "fg_fcn": within_group_r(v, "mIoU_fcn", "Phi_fg"),
           "U_dl": within_group_r(v, "mIoU_dl", "U_image"), "U_fcn": within_group_r(v, "mIoU_fcn", "U_image"),
           "grad_dl": within_group_r(v, "mIoU_dl", "Phi_dl"), "grad_fcn": within_group_r(v, "mIoU_fcn", "Phi_fcn")}
    want = {"fg_dl": -.66, "fg_fcn": -.61, "U_dl": -.44, "U_fcn": -.39, "grad_dl": -.39, "grad_fcn": -.39}
    return all(close(got[k], w, .006) for k, w in want.items()), str({k: round(x, 3) for k, x in got.items()})


@claim("4.2-x", "Sec. 4.2, Fig. 4", "highest scalar-U quartile: Phi_fg Q1 vs Q4 differ by 0.35 in median DL mIoU")
def _():
    g = phi_quartiles(load("voc_isolation_spatial_300_aug.csv"))
    q1, q4 = g.iloc[-1].loc[1], g.iloc[-1].loc[4]
    return close(q1 - q4, .35, .006), f"{q1:.3f} - {q4:.3f} = {q1 - q4:.3f}"


@claim("4.2-e", "Sec. 4.2, nb03 sec. 5", "Phi_fg predicts bg > uniform > fg in 99.8% of triples (Balle2018), 96% (cheng2020)")
def _():
    b = ordering(load("voc_isolation_spatial_300_aug.csv"), "mIoU_dl", "Phi_fg")[1]
    c = ordering(load("voc_isolation_cheng_300_aug.csv"), "mIoU_dl", "Phi_fg")[1]
    return close(b, .998, .001) and close(c, .96, .005), f"Balle2018 {b:.3f}, cheng2020 {c:.3f}"


@claim("4.2-f", "Sec. 4.2", "pixel-space U: fg-only 1.6-1.8x bg-only (median per q), uniform 0.93-0.95x")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    pm = v.groupby(["image_id", "quality", "tau_base", "pattern"]).U_image.mean().unstack()
    fg = pm.fg_only.div(pm.bg_only).groupby(level="quality").median()
    un = pm.uniform.div(pm.bg_only).groupby(level="quality").median()
    ok = fg.min() >= 1.55 and fg.max() < 1.85 and un.min() >= .925 and un.max() < .955
    return ok, f"fg/bg {fg.round(2).to_dict()}, uniform/bg {un.round(2).to_dict()}"


@claim("4.2-g", "Sec. 4.2", "q=4, tau=1.6: uniform to fg-only -0.109 (p<1e-17), uniform to bg-only +0.253 (p<1e-42)")
def _():
    v = load("voc_isolation_spatial_300_aug.csv")
    x = v[(v.quality == 4) & (v.tau_base == 1.6)].groupby(["image_id", "pattern"]).mIoU_dl.mean().unstack()
    dfg, pfg = (x.fg_only - x.uniform).mean(), stats.wilcoxon(x.fg_only, x.uniform).pvalue
    dbg, pbg = (x.bg_only - x.uniform).mean(), stats.wilcoxon(x.bg_only, x.uniform).pvalue
    ok = close(dfg, -.109, .0006) and close(dbg, .253, .0006) and pfg < 1e-17 and pbg < 1e-42
    return ok, f"{dfg:+.3f} (p={pfg:.1e}), {dbg:+.3f} (p={pbg:.1e})"


@claim("4.2-h", "Abstract, Sec. 4.2, nb03 sec. 3", "continuous allocation: monotone 9/9; up to r=0.5, U 0.89-1.04x and D 0.89-1.01x of bg-only; drop up to 25 pts")
def _():
    d = load("voc_isolation_continuous.csv")
    path = ["bg_only", "partial_r0.25", "partial_r0.5", "partial_r0.75", "fg_only"]
    g = d.groupby(["quality", "tau_base", "pattern"])
    m = g.mIoU_dl.mean().unstack()
    u = g.U_image.mean().unstack()
    D = g.D.mean().unstack()
    mono = int((m[path].diff(axis=1).iloc[:, 1:] < 0).all(axis=1).sum())
    ur = u[["partial_r0.25", "partial_r0.5"]].div(u.bg_only, axis=0)
    dr = D[["partial_r0.25", "partial_r0.5"]].div(D.bg_only, axis=0)
    drop = (m.bg_only - m["partial_r0.5"]).max()
    ok = (mono == 9 and ur.values.min() >= .885 and ur.values.max() <= 1.045
          and dr.values.min() >= .885 and dr.values.max() <= 1.015 and close(drop, .25, .006))
    return ok, (f"monotone {mono}/9, U ratio [{ur.values.min():.2f}, {ur.values.max():.2f}], "
                f"D ratio [{dr.values.min():.2f}, {dr.values.max():.2f}], max drop {drop:.3f}")


CONTINUOUS_TABLE = {  # continuous-allocation table (nb03 sec. 3), keyed by (q, tau): mean DL mIoU per pattern, then U / U_bg-only for the last five patterns
    (2, .4): ([.721, .709, .655, .589, .681, .520], [.98, 1.03, 1.32, .94, 2.03]),
    (2, .8): ([.670, .608, .492, .405, .487, .346], [.97, 1.00, 1.21, .93, 1.84]),
    (2, 1.6): ([.555, .415, .321, .307, .307, .280], [.95, .89, .98, .81, 1.29]),
    (4, .4): ([.780, .775, .747, .712, .766, .661], [.99, 1.03, 1.32, .94, 2.04]),
    (4, .8): ([.771, .746, .664, .580, .683, .495], [.97, .98, 1.19, .91, 1.83]),
    (4, 1.6): ([.696, .591, .444, .385, .435, .328], [.95, .93, 1.06, .86, 1.47]),
    (6, .4): ([.794, .789, .764, .741, .784, .723], [.99, 1.04, 1.39, .93, 2.28]),
    (6, .8): ([.796, .778, .739, .690, .770, .625], [.96, .97, 1.28, .87, 2.16]),
    (6, 1.6): ([.751, .712, .619, .527, .661, .372], [.94, .89, 1.04, .81, 1.53]),
}


@claim("4.2-y", "Sec. 4.2, nb03 sec. 3", "continuous-allocation table (54 mIoU means, 45 U ratios); bg-only to r=0.5 at tau=1.6 "
       "drops 13-25 pts; U 1.0-1.4x at r=0.75, 1.3-2.3x at fg-only; uniform puts a median 24% of the variance on the fg")
def _():
    m, ur = continuous_table()
    table = all(np.allclose(m.loc[k].values, a, atol=6e-4) and np.allclose(ur.loc[k].values[1:], b, atol=6e-3)
                for k, (a, b) in CONTINUOUS_TABLE.items())
    drop = (m.bg_only - m["partial_r0.5"]).xs(1.6, level="tau_base")
    r75, fg = ur["partial_r0.75"], ur.fg_only
    share = load("voc_isolation_continuous.csv").groupby("image_id").p_fg.first().median()
    ok = (table and close(drop.min(), .13, .006) and close(drop.max(), .25, .006) and round(r75.min(), 1) == 1.0
          and round(r75.max(), 1) == 1.4 and round(fg.min(), 1) == 1.3 and round(fg.max(), 1) == 2.3 and close(share, .24, .005))
    return ok, (f"table {'matches' if table else 'differs'}; drop {drop.min():.3f}-{drop.max():.3f}; r=0.75 U {r75.min():.2f}-{r75.max():.2f}, "
                f"fg-only {fg.min():.2f}-{fg.max():.2f}; uniform fg share {share:.3f}")


@claim("4.2-aa", "Sec. 4.2, nb03 sec. 2", "illustrative image 1012 (q=4, tau=1.6): mIoU 0.21 fg-only vs 0.99 bg-only, pixel-space U 0.022 "
       "vs 0.017; its 78-point gap is at the 98th percentile, the median gap over the 300 images is 41 points")
def _():
    x = load("voc_isolation_spatial_300_aug.csv").query("quality == 4 and tau_base == 1.6")
    med = x.groupby(["image_id", "pattern"]).mIoU_dl.median().unstack()
    u = x.groupby(["image_id", "pattern"]).U_image.mean().unstack()
    gap = med.bg_only - med.fg_only
    rank = (gap < gap[1012]).mean()
    ok = (close(med.fg_only[1012], .21, .005) and close(med.bg_only[1012], .99, .005) and close(u.fg_only[1012], .022, 5e-4)
          and close(u.bg_only[1012], .017, 5e-4) and round(100 * gap[1012]) == 78 and round(100 * rank) == 98
          and round(100 * gap.median()) == 41)
    return ok, (f"mIoU {med.fg_only[1012]:.3f} / {med.bg_only[1012]:.3f}, U {u.fg_only[1012]:.4f} / {u.bg_only[1012]:.4f}, "
                f"gap {gap[1012]:.3f} above {rank:.1%} of images, median gap {gap.median():.3f}")


@claim("4.2-i", "Sec. 4.2, nb03 sec. 5", "cheng2020 ordering accuracy Phi_fg 52.4/47.1, scalar U 24.3/25.3")
def _():
    c = load("voc_isolation_cheng_300_aug.csv")
    a = [ordering(c, m, p)[0] for p in ["Phi_fg", "U_image"] for m in ["mIoU_dl", "mIoU_fcn"]]
    return all(close(x, w, .0006) for x, w in zip(a, [.524, .471, .243, .253])), str([round(x, 3) for x in a])


@claim("4.2-j", "nb03 sec. 5", "CLIP top-1 accuracy 0.84 deterministic, 0.77 under noise, 0.66 at tau=1.6")
def _():
    c = load("voc_isolation_clip_300.csv")
    clean = c.groupby(["image_id", "quality"]).top1_clean.first().mean()
    noisy, hi = c.top1_correct.mean(), c[c.tau_base == 1.6].top1_correct.mean()
    ok = close(clean, .84, .005) and close(noisy, .77, .006) and close(hi, .66, .006)
    return ok, f"{clean:.3f} / {noisy:.3f} / {hi:.3f}"


# Phi-aware codec
@claim("4.2-k", "Sec. 4.2, nb03 sec. 7", "densified baseline: significant for FCN at 3/4 rates, DL at 1/4 (table values and bpp)")
def _():
    d = load("pareto_sweep_bmshj_densevanilla.csv")
    want = {2: (.216, .0091, .027, .0152, .014), 3: (.316, .0048, .467, .0118, .009),
            4: (.477, .0009, .114, -.0049, .455), 5: (.693, .0011, .868, .0052, .043)}
    msg, ok = [], True
    for q, (wb, wd, wpd, wf, wpf) in want.items():
        dd, b = interp_delta(d, f"phi_q{q}_a2", "mIoU_dl", "vanilla")
        df_, _ = interp_delta(d, f"phi_q{q}_a2", "mIoU_fcn", "vanilla")
        pd_, pf = stats.wilcoxon(dd).pvalue, stats.wilcoxon(df_).pvalue
        ok &= (close(b, wb, 6e-4) and close(dd.mean(), wd, 6e-5) and close(df_.mean(), wf, 6e-5)
               and close(pd_, wpd, 6e-4) and close(pf, wpf, 6e-4))
        msg.append(f"q{q} ({b:.3f} bpp): {dd.mean():+.4f}({pd_:.3f}) {df_.mean():+.4f}({pf:.3f})")
    return ok, "; ".join(msg)


@claim("4.2-l", "Sec. 4.2, nb03 sec. 7", "alpha-sweep, q=4: alpha=2 +0.009/+0.008, alpha=0 about half and not significant; "
       "alpha=2 not significantly better than alpha=0 (p=0.40 DL, 0.92 FCN)")
def _():
    o = load("pareto_sweep_bmshj.csv")
    res, ok = [], True
    for m, w2 in [("mIoU_dl", .009), ("mIoU_fcn", .008)]:
        a0, _ = interp_delta(o, "phi_bmshj_q4_a0", m, "vanilla")
        a2, _ = interp_delta(o, "phi_bmshj_q4_a2", m, "vanilla")
        ok &= close(a2.mean(), w2, 6e-4) and .3 < a0.mean() / a2.mean() < .7 and stats.wilcoxon(a0).pvalue > .05
        res.append((a2.mean(), a0.mean(), stats.wilcoxon(a0).pvalue, stats.wilcoxon(a2, a0).pvalue))
    ok &= close(res[0][3], .40, .006) and close(res[1][3], .92, .006)
    return ok, "; ".join(f"a2 {a:+.4f}, a0 {b:+.4f} (p={c:.2f}), a2 vs a0 p={e:.3f}" for a, b, c, e in res)


@claim("4.2-m", "Sec. 4.2, nb03 sec. 7", "MS-SSIM at Phi-aware bitrates: q2 .748/.546, q3 .770/.591, q4 .782/.615; q5 outside curve; "
       "MS-SSIM equal or better everywhere except DL at q=4 (0.782 vs 0.783)")
def _():
    d = load("pareto_sweep_bmshj_densevanilla.csv")
    ms = load("pareto_msssim_baseline.csv").groupby("codec")[["bpp", "mIoU_dl", "mIoU_fcn"]].mean().sort_values("bpp")
    want = {2: (.748, .546), 3: (.770, .591), 4: (.782, .615)}
    got, ok, worse = {}, True, []
    for q in [2, 3, 4, 5]:
        phi = d[d.codec == f"phi_q{q}_a2"]
        b = phi.bpp.mean()
        if q == 5:
            ok &= b > ms.bpp.max()
            got[q] = f"bpp {b:.3f} > {ms.bpp.max():.3f}"
            continue
        g = (np.interp(b, ms.bpp, ms.mIoU_dl), np.interp(b, ms.bpp, ms.mIoU_fcn))
        ok &= close(g[0], want[q][0], .0006) and close(g[1], want[q][1], .0006)
        worse += [(q, m) for m, x in zip(["DL", "FCN"], g) if x < phi[f"mIoU_{m.lower()}"].mean()]
        got[q] = tuple(round(float(x), 3) for x in g)
    phi4 = d[d.codec == "phi_q4_a2"].mIoU_dl.mean()
    ok &= worse == [(4, "DL")] and close(phi4, .783, .0006)
    return ok, f"{got}; MS-SSIM below Phi-aware only at {worse} (Phi-aware DL q4 {phi4:.3f})"


@claim("4.2-n", "nb03 sec. 7", "cheng2020 (150 images): dmIoU +0.004 DL, +0.005 FCN, 95% bootstrap CIs straddle zero")
def _():
    c = load("pareto_sweep_cheng_n150.csv")
    rng = np.random.default_rng(0)
    out, ok = [], True
    for m, wd in [("mIoU_dl", .004), ("mIoU_fcn", .005)]:
        dd, _ = interp_delta(c, "phi_cheng_q4_a2", m, "vanilla")
        boot = rng.choice(dd, (10000, len(dd))).mean(axis=1)
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ok &= close(dd.mean(), wd, 6e-4) and lo < 0 < hi
        out.append(f"{m[5:]} {dd.mean():+.4f} CI [{lo:+.3f}, {hi:+.3f}]")
    return ok, "; ".join(out)


@claim("4.2-o", "nb03 sec. 7", "foreground/background bit density 1.30 (cheng2020) vs 1.21, 62.8% of 148 images, p=1.6e-8")
def _():
    f = load("fg_bit_concentration.csv").pivot(index="image_id", columns="family", values="concentration").dropna()
    med, frac = f.median(), (f.cheng > f.bmshj).mean()
    p = stats.wilcoxon(f.cheng, f.bmshj).pvalue
    ok = close(med.cheng, 1.30, .005) and close(med.bmshj, 1.21, .005) and close(frac, .628, .0006) and close(p, 1.6e-8, .1e-8)
    return ok, f"{med.cheng:.2f} vs {med.bmshj:.2f}, {frac:.3f} of {len(f)}, p={p:.1e}"


@claim("4.2-v", "nb03 sec. 7", "Phi-aware PSNR is 0.04-0.20 dB below the vanilla curve")
def _():
    d = load("pareto_sweep_bmshj_densevanilla.csv")
    dp = [interp_delta(d, f"phi_q{q}_a2", "psnr", "vanilla")[0].mean() for q in [2, 3, 4, 5]]
    ok = close(max(dp), -.04, .005) and close(min(dp), -.20, .005)
    return ok, ", ".join(f"{x:+.3f}" for x in dp) + " dB"


@claim("4.2-u", "nb03 sec. 7", "task-aware (beta=0.5) +0.030/+0.035 at q2, +0.023/+0.025 at q3 vs Phi-aware +0.011/+0.013, +0.007/+0.013; "
       "q4: beta=0.3 +0.006/+0.025, beta=0.7 n.s., beta=1 FCN -0.041 and DL -0.009 (p=0.17); PSNR 1.4 to 3.1 dB lower, 11 dB lower at beta=1; "
       "rerun reproduces the table within 0.004")
def _():
    t = load("pareto_sweep_taskaware.csv")
    want = {  # codec: (dDL, p_DL, dFCN, p_FCN), None = not stated
        "task_q2_b05": (.030, .027, .035, .007), "task_q3_b05": (.023, .027, .025, .052),
        "phi_q2_a2": (.011, None, .013, None), "phi_q3_a2": (.007, None, .013, None),
        "task_q4_b03": (.006, .06, .025, .001), "task_q4_b10": (None, None, -.041, .001)}
    ok, msg = True, []
    for c, w in want.items():
        got = []
        for m in ["mIoU_dl", "mIoU_fcn"]:
            dd, _ = interp_delta(t, c, m, "vanilla")
            got += [dd.mean(), stats.wilcoxon(dd).pvalue]
        for g, x, tol in zip(got, w, [6e-4, None, 6e-4, None]):
            if x is not None:
                ok &= close(g, x, tol if tol else (6e-3 if x >= .01 else 6e-4))
        msg.append(f"{c} {got[0]:+.3f}({got[1]:.3f})/{got[2]:+.3f}({got[3]:.3f})")
    b07 = [stats.wilcoxon(interp_delta(t, "task_q4_b07", m, "vanilla")[0]).pvalue for m in ["mIoU_dl", "mIoU_fcn"]]
    b10, _ = interp_delta(t, "task_q4_b10", "mIoU_dl", "vanilla")
    ok &= min(b07) > .05 and close(b10.mean(), -.009, 6e-4) and close(stats.wilcoxon(b10).pvalue, .17, .005)
    msg.append(f"beta=0.7 p {b07[0]:.2f}/{b07[1]:.2f}; beta=1 DL {b10.mean():+.4f} (p={stats.wilcoxon(b10).pvalue:.3f})")
    hi = [stats.wilcoxon(interp_delta(t, c, m, "vanilla")[0]).pvalue
          for c in ["task_q5_b05", "task_q6_b05"] for m in ["mIoU_dl", "mIoU_fcn"]]
    psnr = {c: interp_delta(t, c, "psnr", "vanilla")[0].mean() for c in t.codec.unique() if c.startswith("task")}
    mild = [v for c, v in psnr.items() if not c.endswith("b10")]
    p5 = stats.wilcoxon(interp_delta(t, "phi_q5_a2", "mIoU_fcn", "vanilla")[0]).pvalue
    old = load("pareto_sweep_bmshj_densevanilla.csv")
    cols = ["bpp", "mIoU_dl", "mIoU_fcn"]
    common = sorted(set(t.codec) & set(old.codec))
    env = (t.groupby("codec")[cols].mean().loc[common] - old.groupby("codec")[cols].mean().loc[common]).abs().max().max()
    ok &= (min(hi) >= .22 and close(-max(mild), 1.4, .05) and close(-min(mild), 3.1, .05)
           and close(psnr["task_q4_b10"], -11, .5) and env < .004 and close(p5, .07, .005))
    msg.append(f"q5/q6 min p {min(hi):.2f}; PSNR {-max(mild):.2f}-{-min(mild):.2f} dB, beta=1 {psnr['task_q4_b10']:.1f} dB; "
               f"max |rerun - table| {env:.4f}; Phi q5 FCN p={p5:.3f}")
    return ok, "; ".join(msg)


# variance head


@claim("4.2-p", "nb03 sec. 6", "variance head: r = -0.20 / -0.26 / -0.31 (p = 0.013 / 0.0012 / 0.00013) at U_target 0.02 / 0.05 / 0.10; "
       "fg fraction alone p = 0.10-0.16; partial r -0.16 to -0.29; lambda_alloc moves the fg share by 3% at most, "
       "lambda_alloc 0 vs 20 p = 0.77 / 0.26 / 0.38")
def _():
    v, pfg = variance_head()
    rows = []
    for ut, g in v.groupby("ut"):
        im = g.groupby("image_idx")[["share", "mIoU_dl"]].mean().join(pfg)
        r, p = stats.pearsonr(im.share, im.mIoU_dl)
        p_fg = stats.pearsonr(im.p_fg, im.mIoU_dl)[1]
        pr = partial_r(im.share, im.mIoU_dl, im.p_fg)[0]
        sh = g.groupby("la").share.mean()
        cfg = g.groupby(["la", "image_idx"]).mIoU_dl.mean().unstack(0)
        rows.append((r, p, p_fg, pr, abs(sh.iloc[-1] / sh.iloc[0] - 1), stats.wilcoxon(cfg[0.0], cfg[20.0]).pvalue))
    r, p, p_fg, pr, shift, pla = map(np.array, zip(*rows))
    ok = (np.allclose(r, [-.20, -.26, -.31], atol=.006) and np.allclose(p, [.013, .0012, .00013], rtol=.05)
          and round(p_fg.min(), 2) == .10 and round(p_fg.max(), 2) == .16 and round(pr.max(), 2) == -.16
          and round(pr.min(), 2) == -.29 and close(shift.max(), .03, .005) and np.allclose(pla, [.77, .26, .38], atol=.006))
    return ok, (f"r {np.round(r, 3).tolist()} p {[float(f'{x:.2g}') for x in p]}; fg fraction p {np.round(p_fg, 3).tolist()}; "
                f"partial r {np.round(pr, 3).tolist()}; share shift {np.round(100 * shift, 1).tolist()}%; 0 vs 20 p {np.round(pla, 3).tolist()}")


# per-pixel U maps (release assets)


@claim("4.2-r", "nb03 sec. 5", "U2-Net saliency in place of the GT mask: ordering 51.7 / 48.5, correlation with Phi_fg 0.94")
def _():
    sal = np.load(RES / "voc_saliency_rembg_300.npz")
    phi = phi_from_maps("voc_isolation_U_300.npz", {k: sal[k].astype(np.float32) for k in sal.files})
    v = with_phi(load("voc_isolation_spatial_300_aug.csv"), phi)
    dl, fcn = ordering(v, "mIoU_dl", "phi")[0], ordering(v, "mIoU_fcn", "phi")[0]
    rows = v.groupby(["image_id", "quality", "pattern", "tau_base"])[["phi", "Phi_fg"]].mean()
    r = np.corrcoef(rows.phi, rows.Phi_fg)[0, 1]
    ok = close(dl, .517, .0006) and close(fcn, .485, .0006) and close(r, .94, .005)
    return ok, f"DL {dl:.3f}, FCN {fcn:.3f}, r(Phi_pred, Phi_fg) = {r:.3f}"


@claim("4.2-z", "nb03 sec. 5", "U2-Net saliency matches the GT foreground at mean IoU 0.66")
def _():
    sal, gt = np.load(RES / "voc_saliency_rembg_300.npz"), np.load(RES / "voc_fg_masks_120.npz")
    iou = []
    for k in gt.files:
        s, g = sal[k] > 0.5, gt[k] > 0.5
        iou.append((s & g).sum() / (s | g).sum())
    return close(np.mean(iou), .66, .005), f"mean IoU {np.mean(iou):.3f} over {len(iou)} images"


@claim("4.2-s", "nb03 sec. 5", "BLIP: Phi_fg 30.4 vs scalar U 22.9 (897 triples); CLIP: 22.9 vs 15.1 (2,691 triples)")
def _():
    m = np.load(RES / "voc_fg_masks_120.npz")
    masks = {k: m[k].astype(np.float32) for k in m.files}
    out, ok = [], True
    for task, cost, want in [("blip", lambda d: 1.0 - d.BLEU1, (.304, .229, 897)),
                             ("clip", lambda d: d.sim_gt_clean - d.sim_gt, (.229, .151, 2691))]:
        d = load(f"voc_isolation_{task}_300.csv")
        d = with_phi(d.assign(cost=cost(d)), phi_from_maps(f"voc_isolation_{task}_300_U.npz", masks))
        a_phi, _, n = ordering(d, "cost", "phi", cost=True)
        a_u = ordering(d, "cost", "U_image", cost=True)[0]
        ok &= close(a_phi, want[0], .0006) and close(a_u, want[1], .0006) and n == want[2]
        out.append(f"{task} {a_phi:.3f} vs {a_u:.3f} ({n} triples)")
    return ok, "; ".join(out)


# Sec. 4.3 and practical codecs: Encodec, CDC, Kodak, Whisper, GSM8K
@claim("4.3-a", "Sec. 4.3, nb03 sec. 5", "Encodec+Whisper (202 utts <8 s): dWER +0.097/+0.067/+0.011 (voice about 9x silence), silence best 82.7% of 606")
def _():
    a = load("audio_isolation_whisper_300.csv")
    a = a[a.duration_s < 7.99]
    t = a[a.tau_base == 1.6]
    b = t.groupby(["utt_id", "pattern"]).WER.mean().unstack()
    cl = t.groupby("utt_id").wer_clean.first()
    dv, du, ds = [(b[c] - cl).mean() for c in ["voice_only", "uniform", "silence_only"]]
    p = stats.wilcoxon(b.voice_only, b.silence_only, alternative="greater").pvalue
    best = a.groupby(["utt_id", "tau_base", "pattern"]).WER.mean().unstack().idxmin(axis=1)
    frac = (best == "silence_only").mean()
    ok = (a.utt_id.nunique() == 202 and close(dv, .097, .0006) and close(du, .067, .0006)
          and close(ds, .011, .0006) and round(dv / ds) == 9 and p < 1e-24 and close(frac, .827, .0006) and len(best) == 606)
    return ok, f"{a.utt_id.nunique()} utts, {dv:+.3f}/{du:+.3f}/{ds:+.3f} ({dv / ds:.1f}x), p={p:.1e}, {frac:.3f} of {len(best)}"


@claim("4.3-b", "Sec. 4.3, nb01 sec. 4", "CDC (MSE-trained 0.37 bpp, LPIPS-trained 0.70 bpp): MSE minimised at gamma=0 for 24/24 images; "
       "D 0.0034 to 0.055 and 0.0043 to 0.010")
def _():
    out, ok = [], True
    for aux, bpp, w0, w2 in [("00", .37, .0034, .055), ("09", .70, .0043, .010)]:
        d = pd.DataFrame(json.load(open(RES / f"cdc_results_aux{aux}.json")))
        m = d.groupby(["image", "gamma"]).D_mse.mean().unstack()
        n0 = int((m.idxmin(axis=1) == 0).sum())
        ok &= n0 == 24 and close(d.R_bpp.mean(), bpp, .005) and close(m[0.0].mean(), w0, 5.1e-5) and close(m[2.0].mean(), w2, 5.1e-4)
        out.append(f"aux{aux} ({d.R_bpp.mean():.3f} bpp): {n0}/24, {m[0.0].mean():.4f} to {m[2.0].mean():.4f}")
    return ok, "; ".join(out)


@claim("4.3-f", "Sec. 3.2, 4, nb01 sec. 4", "Kodak latent noise and pixel noise: D ~ D_det + U, under the bowl calibrated to D_det "
       "for U < U_x = D_det (2^R - 1) / (2^R + 1) and over it beyond; pixel noise D = D_det + s^2 within 0.11%, U = 0.95 s^2")
def _():
    import pickle
    from urd_theory import d_star

    def bowl(R, U, D_det):  # Gaussian bowl with its minimum at D_det; D = U once saturated
        s2, c = D_det * 2 ** (2 * R), 2 ** (2 * R) - 1
        return np.where(U <= s2 / c, d_star(R, np.minimum(U, s2 / c), np.sqrt(s2)), U)

    def sides_ok(R, D, U, D_det):
        u_x = D_det * (2 ** R - 1) / (2 ** R + 1)
        return bool(np.all((D < bowl(R, U, D_det)) == (U < u_x)))

    kodak = pickle.load(open(RES / "kodak_results.pkl", "rb"))
    ok = all(sides_ok(float(k["R"]), np.asarray(k["D"])[1:], np.asarray(k["U"])[1:], np.asarray(k["D"])[0]) for k in kodak.values())
    ratio = np.concatenate([(np.asarray(k["D"])[1:] - k["D"][0]) / np.asarray(k["U"])[1:] for k in kodak.values()])
    pix = pd.DataFrame(json.load(open(RES / "kodak_pixel_noise.json")))
    pm = pix[pix.sigma > 0].groupby(["q", "sigma"])[["R_bpp", "D_mse", "U", "D_det"]].mean().reset_index()
    ok &= all(sides_ok(g.R_bpp.iloc[0], g.D_mse.values, g.U.values, g.D_det.iloc[0]) for _, g in pm.groupby("q"))
    p = pix[pix.sigma > 0]
    err = ((p.D_mse - p.D_det - p.sigma ** 2) / p.D_mse).abs().max()
    u_ratio = p.U / p.sigma ** 2
    sides = ok
    ok &= close(err, .0011, 5e-5) and close(u_ratio.min(), .95, .005) and close(u_ratio.max(), .95, .005)
    return ok, (f"sides of the bowl as stated: {sides}; latent (D - D_det) / U in [{ratio.min():.2f}, {ratio.max():.2f}]; "
                f"pixel |D - D_det - s^2| / D <= {err:.4f}, U / s^2 in [{u_ratio.min():.3f}, {u_ratio.max():.3f}]")


@claim("4.3-g", "Sec. 4", "Kodak latent noise: PSNR is rate-ordered at low U and the six qualities come within 1 dB of each "
       "other at U = 1e-2 (still 4 dB apart at U = 1e-3)")
def _():
    import pickle
    kodak = pickle.load(open(RES / "kodak_results.pkl", "rb"))
    qs = sorted(kodak)

    def spread(u):  # PSNR range across qualities at uncertainty u, interpolating log D in log U
        ps = [-10 * np.log10(np.exp(np.interp(np.log(u), np.log(np.asarray(kodak[q]["U"])[1:]),
                                              np.log(np.asarray(kodak[q]["D"])[1:])))) for q in qs]
        return max(ps) - min(ps)

    psnr0 = [-10 * np.log10(kodak[q]["D"][0]) for q in qs]
    ok = bool(np.all(np.diff(psnr0) > 0)) and spread(1e-2) < 1.05 and close(spread(1e-3), 4.0, .1)
    return ok, f"PSNR at U=0 {psnr0[0]:.1f}-{psnr0[-1]:.1f} dB; spread across qualities {spread(1e-3):.1f} dB at U=1e-3, {spread(1e-2):.1f} dB at U=1e-2"


@claim("4.3-c", "Sec. 1, 4.3, nb04 sec. 1", "Whisper (30 full-length utts, 2.7-23.7 s): WER 0.068/0.076/0.075/0.133/0.784 at T=0/0.3/0.7/1/1.5 "
       "(10.7x over the T<=0.7 plateau); U_audio 0.021/0.145/0.652/4.09; median r +0.85 [+0.68, +0.91], 67/83 positive, p=7e-9")
def _():
    d = load("whisper_temperature_urd_full.csv")
    w, u = d.groupby("T").WER.mean(), d.groupby("T").U_audio.mean()
    plateau = d[d["T"] <= 0.7].WER.mean()
    rs = group_rs(d[d["T"] > 0], "WER", "U_audio", ("utt_id", "T"))
    lo, hi = boot_median_ci(rs)
    pos = int((rs > 0).sum())
    p = stats.binomtest(pos, len(rs), 0.5, alternative="greater").pvalue
    ok = (d.utt_id.nunique() == 30 and close(plateau, .07, .005) and close(w[1.5] / plateau, 10.7, .05)
          and np.allclose(w.values, [.068, .076, .075, .133, .784], atol=6e-4)
          and np.allclose(u.values[1:], [.021, .145, .652, 4.09], atol=[6e-4, 6e-4, 6e-4, .006])
          and (round(d.duration_s.min(), 1), round(d.duration_s.max(), 1)) == (2.7, 23.7)
          and close(np.median(rs), .85, .006) and close(lo, .68, .006) and close(hi, .91, .006)
          and (pos, len(rs)) == (67, 83) and close(p, 7e-9, .5e-9))
    return ok, (f"{d.utt_id.nunique()} utts ({d.duration_s.min():.1f}-{d.duration_s.max():.1f} s), WER {'/'.join(f'{x:.3f}' for x in w)} "
                f"({w[1.5] / plateau:.1f}x), U {'/'.join(f'{x:.3f}' for x in u.values[1:])}, "
                f"r {np.median(rs):+.2f} [{lo:+.2f}, {hi:+.2f}], {pos}/{len(rs)}, p={p:.1e}")


@claim("4.3-c2", "CHANGES.md, nb04 sec. 1", "Whisper, U_audio_fixed (entropy at T over the full vocabulary; 472 of 480 sampled decodes recovered, "
       "the other 8 at T=1.5): U 0.072/0.285/0.984/8.39; median r +0.82 [+0.62, +0.91], 66/83 positive, p=3e-8")
def _():
    d = load("whisper_temperature_urd_full.csv")
    s = d[d["T"] > 0]
    miss = s[s.U_audio_fixed.isna()]
    u = d.groupby("T").U_audio_fixed.mean()
    rs = group_rs(s.dropna(subset=["U_audio_fixed"]), "WER", "U_audio_fixed", ("utt_id", "T"))
    lo, hi = boot_median_ci(rs)
    pos = int((rs > 0).sum())
    p = stats.binomtest(pos, len(rs), 0.5, alternative="greater").pvalue
    ok = (len(s) - len(miss) == 472 and set(miss["T"]) == {1.5} and (d[d["T"] == 0].U_audio_fixed == 0).all()
          and np.allclose(u.values[1:], [.072, .285, .984, 8.39], atol=[6e-4, 6e-4, 6e-4, .006])
          and close(np.median(rs), .82, .006) and close(lo, .62, .006) and close(hi, .91, .006)
          and (pos, len(rs)) == (66, 83) and close(p, 3e-8, .5e-8))
    return ok, (f"{len(s) - len(miss)} of {len(s)} recovered, U {'/'.join(f'{x:.3f}' for x in u.values[1:])}, "
                f"r {np.median(rs):+.2f} [{lo:+.2f}, {hi:+.2f}], {pos}/{len(rs)}, p={p:.1e}")


@claim("4.3-d", "Sec. 4.3, nb04 sec. 2", "GSM8K (1,024 tokens): accuracy 0.63/0.60/0.50/0.02 (2 of 120 at T=1.5), U_tok 0.026/0.17/0.60/14.9; "
       "27-38 of 120 emit '####' at T<=1; 85% at the limit at T=1.5 (1 of the other 18 correct), none at T<=1; "
       "paired p 0.049 (0.1 vs 1), 5e-5 (1 vs 1.5); in 36 groups median r(incorrect, Phi_ans) -0.16, r(incorrect, U_tok) +0.10")
def _():
    d = load("llm_gsm8k_urd.csv")
    acc, u = d.groupby("T").correct.mean(), d.groupby("T").U_image.mean()
    cap = d.groupby("T").n_tokens.apply(lambda s: (s >= 1024).mean())
    marker = d[d["T"] <= 1].groupby("T").completion.apply(lambda s: s.str.contains("####").sum())
    early = d[(d["T"] == 1.5) & (d.n_tokens < 1024)]
    pp = d.groupby(["problem_id", "T"]).correct.mean().unstack()
    p1, p2 = (stats.wilcoxon(pp[a], pp[b]).pvalue for a, b in [(0.1, 1.0), (1.0, 1.5)])
    d = d.assign(incorrect=1 - d.correct)
    r_phi, r_u = (group_rs(d, "incorrect", x, ("problem_id", "T")) for x in ["Phi_answer", "U_image"])
    ok = (d.problem_id.nunique() == 30 and np.allclose(acc.values, [.63, .60, .50, .02], atol=.006)
          and d[d["T"] == 1.5].correct.sum() == 2
          and np.allclose(u.values, [.026, .17, .60, 14.9], atol=[6e-4, .006, .006, .06])
          and (marker.min(), marker.max()) == (27, 38) and (len(early), int(early.correct.sum())) == (18, 1)
          and cap[[0.1, 0.5, 1.0]].max() == 0 and close(cap[1.5], .85, .006)
          and close(p1, .049, 6e-4) and close(p2, 5e-5, .5e-5)
          and len(r_phi) == len(r_u) == 36 and close(np.median(r_phi), -.16, .006) and close(np.median(r_u), .10, .006))
    return ok, (f"acc {'/'.join(f'{x:.3f}' for x in acc)}, U {'/'.join(f'{x:.3f}' for x in u)}, '####' {marker.min()}-{marker.max()}, "
                f"at limit {cap[1.5]:.2f} ({int(early.correct.sum())} of {len(early)} others correct), p {p1:.3f}, {p2:.1e}; "
                f"{len(r_phi)} groups, r {np.median(r_phi):+.2f} / {np.median(r_u):+.2f}")


@claim("4.3-e", "Sec. 4.3, Fig. 6", "LPIPS-trained CDC: mean MSE minimised at gamma=0, mean LPIPS minimised at gamma=1")
def _():
    d = pd.DataFrame(json.load(open(RES / "cdc_perception_aux09.json")))
    m = d.groupby("gamma")[["D_mse", "P_lpips"]].mean()
    return m.D_mse.idxmin() == 0 and m.P_lpips.idxmin() == 1.0, f"argmin MSE {m.D_mse.idxmin()}, argmin LPIPS {m.P_lpips.idxmin()}"


# not in this release
PENDING = [
    ("4.2-q", "Sec. 4.2, nb03 sec. 5", "SAM2 Cityscapes 52.5% / scalar U 13.1%, loose-prompt VOC 21.4%", "SAM2 result files not in this release"),
    ("4.2-t", "nb03 sec. 5", "NYU depth 16.9%", "NYU result file not in this release"),
]


def run_claims(only=""):
    """Check the claims whose id starts with only (a prefix or a list of prefixes) and print
    one entry per claim. Return the number of failures."""
    prefixes = [only] if isinstance(only, str) else list(only)
    n_fail = 0
    for cid, where, text, fn in CLAIMS:
        if not any(cid.startswith(p) for p in prefixes):
            continue
        try:
            ok, got = fn()
            status = "PASS" if ok else "FAIL"
        except FileNotFoundError as e:
            status, got = "MISSING", f"{e} not found"
        n_fail += status == "FAIL"
        print(f"[{status:7s}] {cid:6s} {text}\n           stated in: {where} | recomputed: {got}")
    for cid, where, text, why in PENDING:
        if any(cid.startswith(p) for p in prefixes):
            print(f"[PENDING] {cid:6s} {text}\n           stated in: {where} | {why}")
    return n_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="",
                    help="check only the claims whose id starts with this prefix")
    args = ap.parse_args()
    sys.exit(1 if run_claims(args.only) else 0)


if __name__ == "__main__":
    main()
