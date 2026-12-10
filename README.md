# Interpreting feature importance under spatial heterogeneity

Replication package for the paper on urban development stages and the interpretation of
SHAP feature importance in regional migration analysis (South Korea, 229 municipalities,
2017–2024).

## Reproduce

```bash
pip install -r requirements.txt
python reproduce.py --core     # canonical model + inference  (~3 min)
python reproduce.py --stages   # core + Table A14, alternative stage definitions (~5 min)
python reproduce.py            # + robustness, appendix, figures (~25 min)
```

`reproduce.py` regenerates the model-based tables, figures and in-text numbers (the fitted model,
SHAP attributions, inference, robustness analyses, and Appendix Tables A6, A10–A14 and B2), then
**asserts them against the values printed in the manuscript** (`src/checks.py`). If a line reads `FAIL`, code and paper
have diverged. There is no other source of truth.

## The two-sample design (read this before changing anything)

| purpose | sample | n |
|---|---|---|
| model selection, estimation, hold-out evaluation | full panel, year-median imputation | train 1,374 / hold-out 458 |
| **SHAP interpretation** | **complete cases only** | **1,480** |

Fitting and interpretation deliberately use different samples. All municipalities inform the
model, but **no imputed value is ever assigned a feature attribution**, and the global and the
stage-stratified attributions rest on one basis, so their ranks are directly comparable.

This is not cosmetic:

* changing the **training** sample to complete cases only moves the global ranking (ρ = 0.82;
  sewerage supply 4 → 8) and flips model selection to XGBoost;
* changing the **evaluation** sample leaves it essentially unchanged (ρ = 0.99).

Both sensitivities are reported in the paper (Section 4.5) and asserted by
`src/appendix_ext.py`.

## Inference

Stage dependence of the importance ranking is tested, not asserted.

* **Cluster bootstrap** (2,000 replications) resamples *municipalities*, not municipality-years,
  so the panel structure is preserved → 95% CI for within-stage ranks.
* **Permutation test** (2,000 permutations) reassigns development-stage labels across
  municipalities → predictor-specific null distribution of the rank range.
  H0: a predictor's importance rank is invariant across spatial regimes.
* **Benjamini–Hochberg FDR** across the twenty simultaneous tests; significance reported at q < 0.05.

Both procedures hold the fitted model fixed. Estimation variability is handled separately by a
bootstrap **with model refitting** (50 replications, Section 4.5).

## Headline values asserted by `reproduce.py`

| | |
|---|---|
| global top-5 (mean \|SHAP\|, ‰) | childcare 2.59 · housing age 1.99 · closeness 1.87 · sewerage 1.85 · PageRank 1.59 |
| PageRank stage ranks (low / int / high) | **1 / 6 / 9**  (q = 0.002) |
| Childcare stage ranks | 2 / 1 / 1  (rank range 1) |
| stage-dependent predictors | **12 of 20** at q < 0.05 |
| signed mean SHAP, PageRank | **−1.70 / +0.72 / +1.18** ‰ |
| signed mean SHAP, childcare | **+0.33 / −0.91 / −1.26** ‰ |
| CatBoost hold-out R² | 0.324 |

Full mode additionally asserts the Section 4.5 / appendix values: the XGBoost stage pattern
(PageRank **1 / 4 / 7**; ρ = 0.92 with the CatBoost ranking), the stage-specific refits
(ρ = 0.36–0.73, Table A11), the missing-data sensitivity (Table A13), the attribution-method
agreement (ρ = 0.77–0.92, Figure A5), the refit bootstrap (PageRank median rank 5), the
leave-one-province-out mean R² (≈ 0.05; Seoul −0.68), and the capital-region transfer
(negative out-of-region R² in 10 of 13 provinces).

## Definition of development stage (Table A14)

The paper defines development stage by density tertiles. `src/stage_definitions.py` repeats the
permutation test on the same fitted model and SHAP matrix under five alternative partitions:
density quartiles and quintiles, population-size tertiles, tertiles of a composite index (first
principal component of the nine clustering indicators), and the four k-means municipal types.

| | |
|---|---|
| stage-dependent predictors (q < 0.05) | 12 under the baseline; **7–10** under the alternatives |
| PageRank | significant under all six definitions (q ≤ 0.003); rank 1–2 in the least developed group, 8–9 in the most developed |
| childcare | contribution changes sign under all six definitions |
| significant under all six | PageRank, sewerage supply, population density |
| significant under none | housing age, business establishments, cultural facilities |
| closeness centrality | significant under the baseline only |

The count of stage-dependent predictors is therefore conditional on the partition; the PageRank
gradient and the childcare sign change are not. The baseline row is asserted to equal Table A10.

Two facts the ranking alone conceals, and which the paper is about: PageRank is the *most*
informative predictor where municipalities are sparsest, yet its contribution there is
*negative*; childcare is the most important predictor everywhere, yet the *sign* of its
contribution reverses across the settlement hierarchy.

## Layout

```
data/panel_2017_2024.csv     229 municipalities × 8 years (1,832 rows)
src/config.py                seeds, hyperparameters, the two samples
src/data.py                  loading, imputation, stage assignment
src/model.py                 the single fitted model and its SHAP matrix
src/inference.py             cluster bootstrap · permutation test · BH-FDR
src/robustness.py            refit bootstrap · spatial cross-validation
src/appendix_ext.py          Tables A6, A11–A13 · attribution agreement · SCA transfer
src/stage_definitions.py     Table A14 · stage dependence under six definitions of development stage
src/table_b2.py              Table B2 · net migration by density and distance tertiles
src/figures.py               Figures 3–5 · Appendix Figures B3, B4, A5–A7 (output files keep the
                             first-submission numbers: Figure_5 = B3, 6 = Fig. 3, 7 = Fig. 4,
                             8 = B4, 9 = Fig. 5)
src/checks.py                the manuscript's numbers
reproduce.py                 entry point
outputs/                     generated (not committed)
```

## Not included

The descriptive analyses of Section 4.2 (the LOWESS curve of Figure 1, the map of Figure 2, the
k-means typology with its diagnostics and profiles in Tables A3 and B3 and Figures A8 and B2, and
Table A9), the model comparison of Table B1 and the hyperparameter search are not part of this
package. The tuned hyperparameters are fixed in `src/config.py` and `src/appendix_ext.py`.

## Reference environment

Python 3.11 · catboost 1.2.10 · xgboost 3.2 · lightgbm 4.6 · scikit-learn 1.7 ·
numpy/pandas/scipy current. All asserted values reproduce in this environment;
gradient-boosting and XGBoost hold-out point estimates can shift by ≤ 0.008 across library
minor versions, which the corresponding appendix note discloses.

## Data

Municipality-level panel compiled from Statistics Korea (KOSIS) resident-registration and
internal-migration statistics and related official series. PageRank and closeness centrality are
computed on annual directed, weighted municipality-to-municipality migration networks
(NetworkX); PageRank enters lagged one year to avoid target leakage.
