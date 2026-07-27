"""Manuscript Figures 5-9 and Appendix Figures A5-A7, generated from the canonical
attributions. Style: serif (STIX), 400 dpi PNG. Called by reproduce.py (full mode)."""
import numpy as np, pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import cm, colors as mcolors
from .config import FEATURES, LABELS, STAGES, SEED, OUT_F, OUT_T

plt.rcParams.update({
    "font.family": "serif", "mathtext.fontset": "stix",
    "font.serif": ["STIXGeneral", "Times New Roman", "DejaVu Serif"],
    "axes.labelsize": 13, "axes.titlesize": 14,
    "xtick.labelsize": 11, "ytick.labelsize": 11,
})
COLS3 = {"low": "#2a6db0", "intermediate": "#f2a97e", "high": "#b6222c"}
NAMES3 = {"low": "Low density", "intermediate": "Intermediate density", "high": "High density"}


def make_main_figures(shap, cc, inf):
    A = np.abs(shap); g = A.mean(0)
    grank = (-g).argsort().argsort() + 1
    order = np.argsort(grank)
    stage = cc["stage"].values

    # ---- Figure 5 ----
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.5, 6.6),
                                   gridspec_kw={"width_ratios": [1, 1.25]})
    top10 = order[:10]; vals10 = g[top10]; y = np.arange(10)[::-1]
    ax1.barh(y, vals10, color="#2a6db0", height=0.62)
    for yi, v in zip(y, vals10):
        ax1.text(v + 0.04, yi, f"{v:.2f}", va="center", fontsize=11)
    ax1.set_yticks(y, [LABELS[FEATURES[i]] for i in top10])
    ax1.set_xlabel("Mean |SHAP| (‰)"); ax1.set_title("(a) Global importance (top 10)")
    ax1.set_xlim(0, max(vals10) * 1.18); ax1.spines[["top", "right"]].set_visible(False)
    cmap = matplotlib.colormaps["coolwarm"]; rng = np.random.default_rng(SEED)
    for row, i in enumerate(order[:5]):
        yc = 4 - row; x = shap[:, i]
        pct = pd.Series(cc[FEATURES[i]]).rank(pct=True).values
        h, edges = np.histogram(x, bins=60)
        dens = h[np.clip(np.digitize(x, edges) - 1, 0, 59)].astype(float); dens /= dens.max()
        jit = rng.uniform(-1, 1, len(x)) * 0.30 * np.sqrt(dens)
        ax2.scatter(x, yc + jit, c=pct, cmap=cmap, s=14, alpha=0.75, edgecolors="none", rasterized=True)
    ax2.axvline(0, ls="--", c="k", lw=1)
    ax2.set_yticks(range(5), [LABELS[FEATURES[i]] for i in order[:5]][::-1])
    ax2.set_xlabel("SHAP contribution (‰)"); ax2.set_title("(b) Local contributions (top 5)")
    ax2.spines[["top", "right"]].set_visible(False)
    sm = cm.ScalarMappable(cmap=cmap, norm=mcolors.Normalize(0, 1))
    cb = fig.colorbar(sm, ax=ax2, ticks=[0.02, 0.5, 0.98], pad=0.02)
    cb.ax.set_yticklabels(["Low", "Mid", "High"]); cb.set_label("Predictor value (percentile)")
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_5.png", dpi=400); plt.close(fig)

    # ---- Figure 6 ----
    Mx = np.zeros((20, 3), int); sig = {}
    for k, i in enumerate(order):
        r = inf[inf.predictor == LABELS[FEATURES[i]]].iloc[0]
        Mx[k] = [r.low, r.intermediate, r.high]; sig[k] = r.fdr_q < 0.05
    labels6 = [LABELS[FEATURES[i]] + (" *" if sig[k] else "") for k, i in enumerate(order)]
    fig, ax = plt.subplots(figsize=(10.6, 10.2))
    im = ax.imshow(Mx, cmap="Blues_r", aspect="auto", vmin=1, vmax=20)
    for r_ in range(20):
        for c_ in range(3):
            v = Mx[r_, c_]
            ax.text(c_, r_, str(v), ha="center", va="center", fontsize=12,
                    color="white" if v <= 7 else "black")
    ax.set_xticks(range(3), ["Low density", "Intermediate density", "High density"], fontsize=13)
    ax.set_yticks(range(20), labels6)
    ax.set_xticks(np.arange(-.5, 3), minor=True); ax.set_yticks(np.arange(-.5, 20), minor=True)
    ax.grid(which="minor", color="w", lw=1.5); ax.tick_params(which="minor", length=0)
    cb = fig.colorbar(im, ax=ax, shrink=0.85, pad=0.02)
    cb.set_label("SHAP-importance rank (1 = most important)")
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_6.png", dpi=400); plt.close(fig)

    # ---- Figure 7 ----
    reg = cc["region_code"].values; regs = np.unique(reg); R = len(regs)
    ridx = {r_: k for k, r_ in enumerate(regs)}
    Sr = np.zeros((R, len(FEATURES))); cr = np.zeros(R)
    for i, r_ in enumerate(reg):
        Sr[ridx[r_]] += A[i]; cr[ridx[r_]] += 1
    reg_stage = pd.Series(stage).groupby(reg).first().loc[regs].values
    rng = np.random.default_rng(SEED)
    focal = ["pagerank_lag1", "closeness"]; fi = [FEATURES.index(f) for f in focal]
    bootm = np.zeros((2000, 3, 2))
    for b in range(2000):
        sel = rng.choice(R, R, replace=True); st = reg_stage[sel]
        for j, s in enumerate(STAGES):
            mset = st == s
            bootm[b, j] = Sr[sel][mset].sum(0)[fi] / cr[sel][mset].sum()
    obs_m = np.array([[A[stage == s, i].mean() for i in fi] for s in STAGES])
    ci_lo = np.percentile(bootm, 2.5, 0); ci_hi = np.percentile(bootm, 97.5, 0)
    ranks7 = {}
    for f in focal:
        r = inf[inf.predictor == LABELS[f]].iloc[0]
        ranks7[f] = [int(r.low), int(r.intermediate), int(r.high)]
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.6))
    for p, (ax, f) in enumerate(zip(axes, focal)):
        v = obs_m[:, p]
        err = np.vstack([v - ci_lo[:, p], ci_hi[:, p] - v])
        ax.bar(range(3), v, color=list(COLS3.values()), edgecolor="black", lw=0.8,
               yerr=err, capsize=5, error_kw=dict(lw=1.4))
        for j in range(3):
            ax.text(j, ci_hi[j, p] + v.max() * 0.05, f"rank {ranks7[f][j]}", ha="center", fontsize=12)
        ax.set_xticks(range(3), ["Low density", "Intermediate", "High density"], fontsize=12)
        ax.set_xlabel("Population-density tier"); ax.set_ylabel("Mean |SHAP| (‰)")
        ax.set_title(["PageRank ($t-1$)", "Closeness centrality"][p])
        ax.set_ylim(0, ci_hi[:, p].max() * 1.22); ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_7.png", dpi=400); plt.close(fig)

    # ---- Figure 8 ----
    focal8 = ["pagerank_lag1", "closeness", "childcare_pk", "house_age"]
    ylabs = ["SHAP: PageRank ($t-1$)", "SHAP: Closeness centrality",
             "SHAP: Childcare facilities", "SHAP: Housing age"]
    fig, axes = plt.subplots(2, 2, figsize=(12.4, 10.6))
    for ax, f, yl in zip(axes.flat, focal8, ylabs):
        i = FEATURES.index(f)
        for s in STAGES:
            mset = stage == s
            ax.scatter(cc.loc[mset, "pop_density"], shap[mset, i], s=16, alpha=0.6,
                       facecolors=COLS3[s], edgecolors=COLS3[s], lw=0.5, rasterized=True)
        ax.set_xscale("log"); ax.axhline(0, ls="--", c="k", lw=1)
        ax.set_xlabel("Population density (log scale)"); ax.set_ylabel(yl)
    handles = [plt.Line2D([], [], marker="o", ls="", color=COLS3[s], label=NAMES3[s]) for s in STAGES]
    fig.legend(handles=handles, loc="upper center", ncol=3, frameon=False, fontsize=12,
               bbox_to_anchor=(0.5, 0.995))
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(OUT_F / "Figure_8.png", dpi=400); plt.close(fig)

    # ---- Figure 9 ----
    i = FEATURES.index("childcare_pk")
    fig, ax = plt.subplots(figsize=(9.6, 7.2))
    sc = ax.scatter(cc["childcare_pk"], shap[:, i], c=cc["seoul_dist_km"], cmap="coolwarm_r",
                    s=34, alpha=0.8, edgecolors="none", rasterized=True)
    ax.axhline(0, ls="--", c="k", lw=1)
    ax.set_xlabel("Childcare facilities (per 1,000 residents)")
    ax.set_ylabel("SHAP contribution of childcare facilities")
    cb = fig.colorbar(sc, ax=ax, pad=0.02); cb.set_label("Distance from Seoul (km)")
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_9.png", dpi=400); plt.close(fig)


def make_appendix_figures():
    """A5 (attribution agreement), A6 (refit-bootstrap rank CIs), A7 (LOPO) from outputs/tables."""
    plt.rcParams.update({"axes.labelsize": 12, "xtick.labelsize": 10, "ytick.labelsize": 10})
    # A5
    C = pd.read_csv(OUT_T / "figureA5_corr.csv", index_col=0)
    fig, ax = plt.subplots(figsize=(7.6, 6.4))
    im = ax.imshow(C.values, cmap="Blues", vmin=0, vmax=1)
    for i in range(len(C)):
        for j in range(len(C)):
            ax.text(j, i, f"{C.values[i, j]:.2f}", ha="center", va="center", fontsize=10,
                    color="white" if C.values[i, j] > 0.6 else "black")
    ax.set_xticks(range(len(C)), C.columns, rotation=30, ha="right")
    ax.set_yticks(range(len(C)), C.columns)
    cb = fig.colorbar(im, ax=ax, shrink=0.85); cb.set_label("Spearman rank correlation")
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_A5.png", dpi=400); plt.close(fig)
    # A6
    bt = pd.read_csv(OUT_T / "tableA6_global_rank_bootstrap.csv").sort_values("median_rank").head(10)
    fig, ax = plt.subplots(figsize=(9.6, 6.2))
    ypos = np.arange(len(bt))[::-1]
    for y, (_, r) in zip(ypos, bt.iterrows()):
        ax.errorbar(r.median_rank, y, xerr=[[r.median_rank - r.lo], [r.hi - r.median_rank]],
                    fmt="o", color="#2a6db0", capsize=4, lw=1.6, ms=6)
    ax.set_yticks(ypos, [LABELS[f] for f in bt.predictor])
    ax.set_xlabel("Bootstrap SHAP-importance rank (median and 95% CI)")
    ax.set_xlim(0.5, 20); ax.grid(axis="x", alpha=0.3)
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_A6.png", dpi=400); plt.close(fig)
    # A7
    NAMES = {11: "Seoul", 26: "Busan", 27: "Daegu", 28: "Incheon", 29: "Gwangju", 30: "Daejeon",
             31: "Ulsan", 41: "Gyeonggi", 43: "Chungbuk", 44: "Chungnam", 46: "Jeonnam",
             47: "Gyeongbuk", 48: "Gyeongnam", 50: "Jeju", 51: "Gangwon", 52: "Jeonbuk"}
    cv = pd.read_csv(OUT_T / "tableA7_spatial_cv.csv").sort_values("r2")
    fig, ax = plt.subplots(figsize=(10.6, 5.8))
    ax.bar(range(len(cv)), cv.r2, color=["#b6222c" if v < 0 else "#2a6db0" for v in cv.r2],
           edgecolor="black", lw=0.6)
    ax.axhline(0, color="k", lw=0.8); ax.axhline(0.35, color="gray", ls="--", lw=1.2)
    ax.text(len(cv) - 0.4, 0.36, "temporal validation (0.35)", ha="right", fontsize=10, color="gray")
    ax.set_xticks(range(len(cv)), [NAMES.get(s, s) for s in cv.sido], rotation=45, ha="right")
    ax.set_ylabel("Out-of-province R²")
    fig.tight_layout(); fig.savefig(OUT_F / "Figure_A7.png", dpi=400); plt.close(fig)
