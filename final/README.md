# Final project: does a late delivery lower the review?

RQ: does a late delivery cause worse customer reviews?

- **Data:** Olist Brazilian e-commerce (Kaggle `olistbr/brazilian-ecommerce`). 94,010 delivered orders with a review; 7,494 (8.0%) late.
- **Treatment:** `late` (delivered after the estimated date). Secondary: `days_late` (continuous).
- **Outcomes:** `review_score` (1–5, treated as continuous), `low_review` (≤ 2 stars), `five_star` (PSM only).
- **Confounders:** est_lead_days, price, freight, n_items, weight, n_sellers, distance_km, same_state,
  category, customer_state, seller_state, month, year.
- **Deliverables (due Dec 8):** 12-minute talk + PPT + HTML export of the notebooks.
- **Grading goal:** validate the causal estimates, question each method's assumptions given this data,
  and conclude which methods are our "go-to" methods.

**Result:** a late delivery lowers the review by about 1.7 stars. Every method agrees, and adjusting barely moves the naive gap.

## Data decisions
- Keep reviews written before delivery
- `low_review` = 1 if `review_score` <= 2.
- Identify customers with `customer_unique_id`, not `customer_id` (`customer_id` is per order).
- `data/olist_clean.csv` is created by running `prep.py`, which reads in the raw files downloaded from Kaggle (throw 'em in `data/raw/`).

## Done
- [x] **Data (Cam):** `prep.py` builds `olist_clean.csv`.
- [x] **EDA (Cam, Sabayna):** `eda.ipynb` covers outcome skew, dose-response by days late, the pre-delivery review check, imbalance, overlap, and seller/customer clustering. It also has first-pass OLS, IPW and DML.
- [x] **DAG + naive baseline (Minhae):** chose G_pruned by BIC. Naive gap: −1.73 stars (−1.78, −1.68), +45 pp 1–2 star reviews. Was −0.54 with pre-delivery reviews dropped.
- [x] **Sensitivity (Minhae):** E-value ≈ 6 for stars (≈ 11 for 1–2 star reviews): unobserved seller quality would need RR ≈ 6 with both lateness and bad reviews to explain the effect away. No measured confounder comes close (≈ 1.5–2x). In `dag_baseline.ipynb` §5.1.
- [x] **PSM (Oliver):** all 7,494 late orders matched, max |SMD| 0.03 after matching. ATT −1.72 stars (−1.76, −1.68), +45 pp 1–2 star reviews. Paired t and Wilcoxon tests p < 0.001. Also reran with pre-delivery reviews dropped (−0.55).
- [x] **DML / meta-learners (Sabayna):** DoWhy, seller-clustered OLS, EconML DML and a causal forest, plus CausalML S/T/X-learners. Everything lands between −1.57 and −1.78. Includes DoWhy refuters (placebo, random common cause, 80% subset), a DML placebo, and CATE by distance and price.

## **Methods used:

| method | assumes | holds here? | estimate (CI) |
|---|---|---|---|
| Naive | no confounding at all | ✗ (DAG rejects it) | −1.73 |
| OLS | linear effects, no hidden confounders | mostly; SEs clustered by seller | −1.70 (−1.75, −1.66) |
| PSM | overlap, all confounders measured | ✓ balance 0.03, all matched | −1.72 (−1.76, −1.68) |
| DML | all confounders measured, good nuisance models | ✓ placebo ≈ 0; CI not seller-clustered | −1.67 (−1.71, −1.64) |
| S-learner | the model picks up a treatment that's only 8% of orders | ✗ shrinks toward 0 | −1.57 |

For final reporting, we could go with PSM and DML. First, PSM because it's interpretable and the balance checks are quick to understand and verify. DML, because it's more rigorous. Fortunately for us, both tell us the same story, so we just have extra evidence to support our finding! We can then add in what we learned from the X-learner to say the effect is stronger for higher cost items (makes sense). 

## Python

| file | what it does |
|---|---|
| `prep.py` | Merges the raw Kaggle tables (`data/raw/`) into one row per delivered order with a review. Writes `data/olist_clean.csv`. |
| `eda.ipynb` | EDA plus first-pass estimates. Optional; not needed to reproduce results. |
| `dag_baseline.ipynb` | Compares candidate DAGs, picks one (G_pruned), saves the adjustment set, runs the naive late vs. on-time comparison. |
| `propensity-score-matching.ipynb` | Propensity score matching (3 on-time matches per late order): balance checks, ATT with bootstrap CIs, paired tests. |
| `dml-meta-learners.ipynb` | DoWhy, EconML (DML, causal forest) and CausalML (S/T/X-learners); compares them with the naive gap and PSM, with CATE by distance, price and category. |

## data/

| file | contains |
|---|---|
| `raw/` | Raw Kaggle CSVs. Not committed; download them yourself. |
| `olist_clean.csv` | The analysis dataset. Every notebook reads it. |
| `README.md` | Column definitions and row counts. |

## figures/

| file | made by | shows |
|---|---|---|
| `stars_by_late.png` | dag_baseline | Review star distribution, late vs. on time |
| `dag_theory.png` | dag_baseline | Theory DAG (DAG A) |
| `dag_final.png` | dag_baseline | Chosen DAG (G_pruned) |
| `dag_slide.png` | dag_baseline | Chosen DAG with confounders grouped, for the deck |
| `naive_forest.png` | dag_baseline | Naive gap with 95% CIs |
| `naive_by_days_late.png` | dag_baseline | Naive gap by days late |
| `time_confounding.png` | dag_baseline | Late share and mean review by purchase month |
| `psm_balance.png` | propensity-score-matching | Covariate balance before / after matching |
| `psm_overlap.png` | propensity-score-matching | the overlap is soooo good |
| `dml_meta_comparison.png` | dml-meta-learners | Estimates from every method, with CIs |
| `dml_meta_cate.png` | dml-meta-learners | Effect of late by distance and price |

## results/

| file | made by | contains |
|---|---|---|
| `dag_final.gml` | dag_baseline | Chosen DAG (load with `networkx.read_gml`) |
| `dag_theory.gml` | dag_baseline | Theory DAG |
| `dag_bic.csv` | dag_baseline | BIC score of each candidate DAG |
| `dag_adjustment_sets.csv` | dag_baseline | Confounders to control for (team list and the DAG's minimal set) |
| `naive_baseline.csv` | dag_baseline | Naive estimates with CIs |
| `psm/scores.csv` | propensity-score-matching | Propensity score and match weight for every order |
| `psm/pairs.csv` | propensity-score-matching | Each late order and its matched on-time orders |
| `psm/matched.csv` | propensity-score-matching | Matched sample. Use it for follow-up analysis (weight by `weight_psm`) |
| `psm/estimates.csv` | propensity-score-matching | ATT with 95% bootstrap CIs |
| `dml_meta/estimates.csv` | dml-meta-learners | Every estimate (method, package, estimand, outcome, CI) |

## To reproduce

1. Download the Kaggle dataset and unzip it into `final/data/raw/`.
2. From `final/`, run `python prep.py`. This writes `data/olist_clean.csv`.
3. Run the notebooks in `final/`, in this order: `dag_baseline.ipynb`, `propensity-score-matching.ipynb`, `dml-meta-learners.ipynb`. `eda.ipynb` is optional.
