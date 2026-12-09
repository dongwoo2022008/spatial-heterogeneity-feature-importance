"""Appendix Table A14 (Section 4.5): sensitivity of stage dependence to the definition of
development stage.

The fitted model and its SHAP attributions are held fixed; only the municipal partition changes.
Six definitions are compared: density tertiles (the baseline of the paper), density quartiles and
quintiles, population-size tertiles, tertiles of a composite index (first principal component of
the nine clustering indicators), and the four k-means municipal types.

The permutation test uses the same random stream as src/inference.py (2,000 cluster-bootstrap
draws, then 2,000 label permutations), so the baseline row reproduces Table A10 exactly; this is
asserted below.
"""
from decimal import Decimal, ROUND_HALF_UP
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from scipy.stats import spearmanr
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from .config import FEATURES, LABELS, SEED, N_PERM, N_BOOT_STAGE, OUT_T
from . import inference as I
from .checks import EXPECTED as E, check

# the nine indicators of the municipal typology (Section 3.3.1)
TYPOLOGY = ["pop_density", "house_age", "aging_ratio", "seoul_dist_km", "childcare_pk",
            "ln_pop", "youth_ratio", "fiscal_indep", "extinction_risk"]
BASE = "Density tertiles (baseline)"

def q3(v):
    """One display rule for every output file: 4-decimal q-value, rounded half-up to 3."""
    return str(Decimal(f"{float(v):.4f}").quantize(Decimal("0.001"), rounding=ROUND_HALF_UP))

def partitions(raw):
    reg = raw.groupby("region_code")[TYPOLOGY].mean()
    cut = lambda s, k: pd.qcut(s, k, labels=[str(i + 1) for i in range(k)]).astype(str)
    part = {BASE: cut(reg["pop_density"], 3),
            "Density quartiles": cut(reg["pop_density"], 4),
            "Density quintiles": cut(reg["pop_density"], 5),
            "Population-size tertiles": cut(reg["ln_pop"], 3)}
    r9 = reg.dropna()                                    # 224 municipalities with all nine indicators
    Z = StandardScaler().fit_transform(r9[TYPOLOGY])
    pc1 = pd.Series(PCA(2).fit_transform(Z)[:, 0], index=r9.index)
    if np.corrcoef(pc1, np.log(r9["pop_density"]))[0, 1] < 0: pc1 = -pc1   # higher = denser
    part["Composite-index tertiles (PC1)"] = cut(pc1, 3)
    km = pd.Series(KMeans(4, n_init=10, random_state=SEED).fit_predict(Z), index=r9.index)
    order = r9.groupby(km)["pop_density"].mean().sort_values().index.tolist()   # label by mean density
    part["k-means typology (four types)"] = km.map({c: str(i + 1) for i, c in enumerate(order)})
    return part

def analyse(labels_by_region, shap, A, cc):
    lab = cc["region_code"].map(labels_by_region)
    keep = lab.notna().values
    a, s, sv, rg = A[keep], lab[keep].values, shap[keep], cc["region_code"].values[keep]
    groups = sorted(set(s))
    ranks = lambda g: np.vstack([(-a[g == k].mean(0)).argsort().argsort() + 1 for k in groups])
    obs = ranks(s); rr = obs.max(0) - obs.min(0)
    rng = np.random.default_rng(SEED)
    regs = np.unique(rg)
    for _ in range(N_BOOT_STAGE): rng.choice(regs, len(regs), replace=True)   # keep the stream of inference.py
    rs = pd.Series(s, index=rg).groupby(level=0).first()
    null = np.zeros((N_PERM, len(FEATURES)))
    for p in range(N_PERM):
        pm = dict(zip(rs.index, rng.permutation(rs.values)))
        r = ranks(np.array([pm[x] for x in rg])); null[p] = r.max(0) - r.min(0)
    pv = np.maximum((null >= rr).mean(0), 1 / N_PERM)
    return dict(groups=groups, n_obs=int(keep.sum()), n_reg=len(rs), obs=obs, rr=rr,
                q=np.round(I.bh(pv), 4), signed=np.vstack([sv[s == k].mean(0) for k in groups]))

def run_stage_definitions(S, shap, A, cc, inf):
    res = {k: analyse(v, shap, A, cc) for k, v in partitions(S["raw"]).items()}
    base = res[BASE]; base_sig = set(np.where(base["q"] < .05)[0])
    canon = inf.set_index("predictor")["fdr_q"]
    same = all(abs(base["q"][i] - canon[LABELS[f]]) < 1e-9 for i, f in enumerate(FEATURES))
    iP, iC = FEATURES.index("pagerank_lag1"), FEATURES.index("childcare_pk")
    rows = []
    for k, r in res.items():
        sig = set(np.where(r["q"] < .05)[0])
        rows.append({"partition": k, "groups": len(r["groups"]), "municipalities": r["n_reg"],
                     "observations": r["n_obs"], "n_stage_dependent": len(sig),
                     "shared_with_baseline": len(sig & base_sig),
                     "rho_rank_range_vs_baseline": round(float(spearmanr(r["rr"], base["rr"]).correlation), 2),
                     "pagerank_ranks": "/".join(map(str, r["obs"][:, iP])), "pagerank_q": q3(r["q"][iP]),
                     "pagerank_signed_shap_lowest": round(float(r["signed"][0, iP]), 2),
                     "pagerank_signed_shap_highest": round(float(r["signed"][-1, iP]), 2),
                     "childcare_ranks": "/".join(map(str, r["obs"][:, iC])),
                     "childcare_signed_shap_lowest": round(float(r["signed"][0, iC]), 2),
                     "childcare_signed_shap_highest": round(float(r["signed"][-1, iC]), 2)})
    out = pd.DataFrame(rows); out.to_csv(OUT_T / "tableA14_stage_definition_sensitivity.csv", index=False)
    det = pd.DataFrame({"predictor": [LABELS[f] for f in FEATURES]})
    for k, r in res.items():
        det[k + " | ranks"] = ["/".join(map(str, r["obs"][:, i])) for i in range(len(FEATURES))]
        det[k + " | q"] = [q3(v) for v in r["q"]]
    n_sig = np.vstack([r["q"] < .05 for r in res.values()]).sum(0)
    det["significant_in_n_of_6"] = n_sig
    det.to_csv(OUT_T / "tableA14_detail_by_predictor.csv", index=False)

    alt = out[out.partition != BASE]
    names = lambda mask: sorted(LABELS[f] for f, m in zip(FEATURES, mask) if m)
    ok = [check("A14 baseline row equals Table A10", bool(same), True),
          check("A14 stage-dependent predictors by definition", out.n_stage_dependent.tolist(), E["a14_n_stage_dependent"]),
          check("A14 shared with baseline", out.shared_with_baseline.tolist(), E["a14_shared_with_baseline"]),
          check("A14 PageRank ranks by definition", out.pagerank_ranks.tolist(), E["a14_pagerank_ranks"]),
          check("A14 PageRank max q", max(float(r["q"][iP]) for r in res.values()) <= 0.003, True),
          check("A14 childcare sign change under every definition",
                bool(((out.childcare_signed_shap_lowest > 0) & (out.childcare_signed_shap_highest < 0)).all()), True),
          check("A14 PageRank sign change under every definition",
                bool(((out.pagerank_signed_shap_lowest < 0) & (out.pagerank_signed_shap_highest > 0)).all()), True),
          check("A14 significant under all six", names(n_sig == 6), E["a14_all_six"]),
          check("A14 significant under none", names(n_sig == 0), E["a14_none"]),
          check("A14 closeness centrality significant in", int(n_sig[FEATURES.index("closeness")]), 1)]
    return ok
