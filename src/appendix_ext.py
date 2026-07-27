"""Appendix Tables A5(fig)-A13 and Section 4.5 values not covered by robustness.py.

Every printed value is asserted against the manuscript (src/checks.py).
Heavy; skipped by --core.
"""
import numpy as np, pandas as pd, warnings; warnings.filterwarnings("ignore")
from sklearn.metrics import r2_score
from scipy.stats import spearmanr
from .config import FEATURES, LABELS, TARGET, CATBOOST, STAGES, SEED, OUT_T
from . import model as M
from .checks import EXPECTED as E, check

XGB_PARAMS = dict(n_estimators=658, learning_rate=0.011, max_depth=11, subsample=0.6553,
                  colsample_bytree=0.6484, reg_lambda=4.0945, random_state=SEED)
LGBM_PARAMS = dict(n_estimators=988, learning_rate=0.0559, num_leaves=68, feature_fraction=0.707,
                   bagging_fraction=0.8556, bagging_freq=1, reg_lambda=3.6675,
                   random_state=SEED, verbose=-1)
RF_PARAMS = dict(n_estimators=350, max_depth=20, min_samples_leaf=1, max_features=0.5726,
                 random_state=SEED, n_jobs=-1)
FOLDS = [(2019, 2020), (2020, 2021), (2021, 2022)]


def _cv(frame, ctor):
    sc = []
    for te, va in FOLDS:
        tr = frame[frame.year <= te]; v = frame[frame.year == va]
        m = ctor(); m.fit(tr[FEATURES], tr[TARGET])
        sc.append(r2_score(v[TARGET], m.predict(v[FEATURES])))
    return float(np.mean(sc))


def run_appendix(S, m_cat, shap_cat, A_cat, cc):
    import xgboost as xgb, lightgbm as lgb
    from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
    from sklearn.linear_model import Ridge
    from sklearn.tree import DecisionTreeRegressor
    from catboost import CatBoostRegressor

    ok = []
    train, hold, imp = S["train"], S["holdout"], S["imputed"]
    stage = cc["stage"].values
    g_cat = A_cat.mean(0)

    # ---- Table A12 : XGBoost cross-check ----------------------------------
    mx = xgb.XGBRegressor(**XGB_PARAMS)
    mx.fit(train[FEATURES], train[TARGET])
    xs = mx.get_booster().predict(xgb.DMatrix(cc[FEATURES]), pred_contribs=True)[:, :-1]
    xA = np.abs(xs); g_x = xA.mean(0)
    xr = {s: (-xA[stage == s].mean(0)).argsort().argsort() + 1 for s in STAGES}
    i_pr = FEATURES.index("pagerank_lag1")
    pd.DataFrame({"predictor": [LABELS[f] for f in FEATURES],
                  "cat_rank": (-g_cat).argsort().argsort() + 1,
                  "xgb_rank": (-g_x).argsort().argsort() + 1,
                  **{f"xgb_{s}": xr[s] for s in STAGES}}).to_csv(OUT_T / "tableA12_xgboost.csv", index=False)
    ok.append(check("A12 XGB PageRank stage ranks", [int(xr[s][i_pr]) for s in STAGES],
                    E["xgb_pagerank_stage_ranks"]))
    ok.append(check("A12 rho(XGB, CatBoost)", round(float(spearmanr(g_x, g_cat).correlation), 2),
                    E["rho_xgb_cat"]))

    # ---- Table A11 : stage-specific refits --------------------------------
    rows = []
    part = {s: (-A_cat[stage == s].mean(0)).argsort().argsort() + 1 for s in STAGES}
    for s in STAGES:
        tr = train[train.stage == s]; sub = cc[cc.stage == s]
        mb = CatBoostRegressor(**CATBOOST); mb.fit(tr[FEATURES], tr[TARGET])
        rr = (-np.abs(M.shap_matrix(mb, sub)).mean(0)).argsort().argsort() + 1
        rows.append(dict(stage=s, n_train=len(tr),
                         rho=round(float(spearmanr(rr, part[s]).correlation), 2)))
    a11 = pd.DataFrame(rows); a11.to_csv(OUT_T / "tableA11_stage_refit.csv", index=False)
    ok.append(check("A11 rho range", [float(a11.rho.min()), float(a11.rho.max())],
                    E["stage_refit_rho_range"]))

    # ---- Table A13 : missing-data sensitivity -----------------------------
    cc_train = cc[cc.year <= 2022]
    ok.append(check("A13 complete-case train n", len(cc_train), E["n_cc_train"]))
    mcc = CatBoostRegressor(**CATBOOST); mcc.fit(cc_train[FEATURES], cc_train[TARGET])
    g_cc = np.abs(M.shap_matrix(mcc, cc_train)).mean(0)          # evaluated on its training sample
    r_cc = (-g_cc).argsort().argsort() + 1
    ok.append(check("A13 rho(cc-trained, canonical)", round(float(spearmanr(g_cc, g_cat).correlation), 2),
                    E["rho_cc_cat"]))
    ok.append(check("A13 sewerage rank (cc-trained)", int(r_cc[FEATURES.index("sewer_supply")]),
                    E["sewerage_rank_cc"]))
    cat_cv = _cv(cc, lambda: CatBoostRegressor(**CATBOOST))
    xgb_cv = _cv(cc, lambda: xgb.XGBRegressor(**XGB_PARAMS))
    ok.append(check("A13 XGB beats CatBoost on cc validation", bool(xgb_cv > cat_cv), True))
    g_full = np.abs(M.shap_matrix(m_cat, imp)).mean(0)           # evaluation-sample swap
    ok.append(check("A13 rho(eval-sample swap)", round(float(spearmanr(g_full, g_cat).correlation), 2),
                    E["rho_eval_swap"]))
    pd.DataFrame({"quantity": ["n_train", "cat_cv", "xgb_cv", "rho_vs_canonical", "sewerage_rank"],
                  "complete_case": [len(cc_train), round(cat_cv, 3), round(xgb_cv, 3),
                                    round(float(spearmanr(g_cc, g_cat).correlation), 2),
                                    int(r_cc[FEATURES.index("sewer_supply")])]}
                 ).to_csv(OUT_T / "tableA13_missing_data.csv", index=False)

    # ---- Figure A5 data : attribution-method agreement --------------------
    ml = lgb.LGBMRegressor(**LGBM_PARAMS); ml.fit(train[FEATURES], train[TARGET])
    lA = np.abs(ml.predict(cc[FEATURES], pred_contrib=True)[:, :-1]).mean(0)
    mr = RandomForestRegressor(**RF_PARAMS); mr.fit(train[FEATURES], train[TARGET])
    rng = np.random.default_rng(SEED)
    X = cc[FEATURES].reset_index(drop=True); y = cc[TARGET].values
    base = 1 - ((y - m_cat.predict(X))**2).sum() / ((y - y.mean())**2).sum()
    perm = np.zeros((10, len(FEATURES)))
    for r in range(10):
        for j, f in enumerate(FEATURES):
            Xp = X.copy(); Xp[f] = rng.permutation(Xp[f].values)
            perm[r, j] = base - (1 - ((y - m_cat.predict(Xp))**2).sum() / ((y - y.mean())**2).sum())
    Mimp = pd.DataFrame({"CatBoost SHAP": g_cat, "XGBoost SHAP": g_x, "LightGBM SHAP": lA,
                         "Random-forest gain": mr.feature_importances_,
                         "Permutation importance": perm.mean(0)},
                        index=[LABELS[f] for f in FEATURES])
    C = Mimp.corr(method="spearman")
    Mimp.to_csv(OUT_T / "figureA5_importances.csv"); C.to_csv(OUT_T / "figureA5_corr.csv")
    v = C["CatBoost SHAP"].drop("CatBoost SHAP")
    ok.append(check("A5 rho range vs CatBoost", [round(float(v.min()), 2), round(float(v.max()), 2)],
                    E["attribution_rho_range"]))

    # ---- Table A6 : hold-out bootstrap ------------------------------------
    models = {
        "Linear regression": Ridge(alpha=1.0),
        "Decision tree": DecisionTreeRegressor(max_depth=5, min_samples_split=11,
                                               min_samples_leaf=13, random_state=SEED),
        "Random forest": RandomForestRegressor(**RF_PARAMS),
        "Gradient boosting": GradientBoostingRegressor(n_estimators=587, learning_rate=0.0146,
                                                       max_depth=6, subsample=0.984, random_state=SEED),
        "XGBoost": xgb.XGBRegressor(**XGB_PARAMS),
        "LightGBM": lgb.LGBMRegressor(**LGBM_PARAMS),
        "CatBoost": CatBoostRegressor(**CATBOOST),
    }
    y = hold[TARGET].values; sido = hold["sido"].values
    preds = {}
    for name, mm in models.items():
        mm.fit(train[FEATURES], train[TARGET])
        preds[name] = np.asarray(mm.predict(hold[FEATURES]))
    rng = np.random.default_rng(SEED)
    n = len(y); blocks = np.unique(sido)
    bidx = {b: np.where(sido == b)[0] for b in blocks}
    idx_obs = rng.integers(0, n, (2000, n))
    idx_blk = [np.concatenate([bidx[s] for s in rng.choice(blocks, len(blocks), replace=True)])
               for _ in range(2000)]
    def r2(yy, pp):
        return 1 - ((yy - pp)**2).sum() / ((yy - yy.mean())**2).sum()
    catp = preds["CatBoost"]
    rows = []
    for name, p in preds.items():
        obs = np.array([r2(y[i], p[i]) for i in idx_obs])
        blk = np.array([r2(y[i], p[i]) for i in idx_blk])
        rows.append(dict(model=name, r2=round(r2(y, p), 3),
                         ci_obs_lo=round(np.percentile(obs, 2.5), 3), ci_obs_hi=round(np.percentile(obs, 97.5), 3),
                         ci_blk_lo=round(np.percentile(blk, 2.5), 3), ci_blk_hi=round(np.percentile(blk, 97.5), 3),
                         dr2=round(r2(y, catp) - r2(y, p), 3)))
    a6 = pd.DataFrame(rows); a6.to_csv(OUT_T / "tableA6_holdout_bootstrap.csv", index=False)
    ok.append(check("A6 CatBoost hold-out R2", float(a6[a6.model == "CatBoost"].r2.iloc[0]),
                    E["catboost_holdout_r2"], tol=0.0005))

    # ---- capital-region transfer ------------------------------------------
    SCA = [11, 28, 41]
    ms = CatBoostRegressor(**CATBOOST)
    ms.fit(imp[imp.sido.isin(SCA)][FEATURES], imp[imp.sido.isin(SCA)][TARGET])
    res = {}
    for s in sorted(imp.sido.unique()):
        if s in SCA: continue
        te = imp[imp.sido == s]
        if len(te) < 10: continue
        res[int(s)] = round(float(r2_score(te[TARGET], ms.predict(te[FEATURES]))), 3)
    pd.Series(res).to_csv(OUT_T / "tableA_sca_transfer.csv")
    ok.append(check("SCA transfer negative provinces", sum(v < 0 for v in res.values()),
                    E["sca_negative_provinces"]))
    return ok
