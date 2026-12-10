"""Appendix Table B2 (Section 4.2): net migration by population-density tertile and distance
from the capital.

Municipality-level means of the annual net migration rate over 2017-2024 are cross-classified by
the density tertiles that define the urban development stages (src/data.py) and by tertiles of
distance from Seoul. Municipalities without a density or distance value are excluded (227 remain).
eta^2 is the share of between-municipality variance explained by each tertile classification.
"""
import pandas as pd
from .config import OUT_T, STAGES, TARGET
from . import data as D
from .checks import EXPECTED as E, check

DIST = ["near", "intermediate", "far"]

def eta2(reg, col):
    m = reg["net"].mean()
    ssb = sum(len(g) * (g.mean() - m) ** 2 for _, g in reg.groupby(col, observed=True)["net"])
    return ssb / ((reg["net"] - m) ** 2).sum()

def run_table_b2(S):
    raw = S["raw"].copy()
    raw["stage"] = D.assign_stage(raw)
    reg = raw.groupby("region_code").agg(net=(TARGET, "mean"), dist=("seoul_dist_km", "mean"),
                                         stage=("stage", "first"))
    reg = reg.dropna(subset=["stage", "dist"])
    reg["distance"] = pd.qcut(reg["dist"], 3, labels=DIST)
    g = reg.groupby(["stage", "distance"], observed=False)["net"]
    cells = pd.DataFrame({"mean": g.mean().round(2), "n": g.size()}).reset_index()
    allc = reg.groupby("stage")["net"].agg(["mean", "std", "count"]).reindex(STAGES).round(2)
    out = cells.pivot(index="stage", columns="distance", values=["mean", "n"]).reindex(STAGES)
    out.columns = [f"{d}_{s}" for s, d in out.columns]
    out = out.join(allc.rename(columns={"mean": "all_mean", "std": "all_sd", "count": "all_n"}))
    out.to_csv(OUT_T / "tableB2_density_by_distance.csv")
    eta = [round(eta2(reg, "stage"), 3), round(eta2(reg, "distance"), 3)]
    pd.Series(eta, index=["eta2_density", "eta2_distance"]).to_csv(OUT_T / "tableB2_eta2.csv")
    ok = [check("B2 municipalities", len(reg), E["b2_n"]),
          check("B2 tier means (all)", allc["mean"].tolist(), E["b2_all_mean"]),
          check("B2 intermediate tier near/far",
                [round(float(out.loc["intermediate", "near_mean"]), 2),
                 round(float(out.loc["intermediate", "far_mean"]), 2)], E["b2_intermediate_near_far"]),
          check("B2 eta2 density/distance", eta, E["b2_eta2"])]
    return ok
