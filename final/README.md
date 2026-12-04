# Final project: does a late delivery lower the review?

Treatment `late` (delivered after the promised date). Outcomes `review_score` (1–5) and `low_review` (≤ 2 stars).

## Project
Causal question: does a late delivery cause worse customer reviews?
- Data: Olist Brazilian e-commerce (Kaggle `olistbr/brazilian-ecommerce`), 94,010 delivered orders with a review; 89,025 after dropping pre-delivery reviews
- Treatment: `late` (delivered after the estimated date). Secondary: `days_late` (continuous).
- Outcome: `review_score` (1-5, treated as continuous).
- Confounders: est_lead_days, price, freight, n_items, weight, n_sellers, distance_km, same_state,
  category, customer_state, seller_state, month, year.
- Deliverables (due Dec 8): 12-minute talk + PPT + HTML export of the notebook.
- Grading goal: validate the causal estimates, question each method's assumptions given this data,
  and conclude which methods are our "go-to" methods.

## Data decisions
- `low_review` = 1 if `review_score` <= 2.
- Identify customers with `customer_unique_id`, not `customer_id` (`customer_id` is per order).
- `final/data/olist_clean.csv` is the main dataset for all effect estimates.
- Cleaned dataset is built by `python final/prep.py` (seed 42); see `final/data/README.md`.

## Open analysis tasks (roadmap)
Team assignments:
- **Minhae -- DAG + naive baseline.** Draw the causal DAG; naive late vs. on-time difference as the baseline.
- **Oliver -- PSM.** Propensity score matching (balance check, CI).
- **Sabayna -- DML / meta-learners.** DML; meta-learners (S/T/X) for CATE, compared with DML CATE by distance.
- **Cam -- data cleaning + EDA + standardized datasets.** Run eda.ipynb and fill in its section 9 notes;
  maintain `final/prep.py` and `final/data/`. The timing decision is made (see Data decisions)

Shared (not yet assigned):
- Clustered standard errors by seller and by `customer_unique_id` (OLS) -- compare CI width to HC1.
- Bootstrap CI for IPW; check weight extremes / trimming.
- Sensitivity to unobserved confounding: DoWhy `add_unobserved_common_cause` refuter and/or E-values.
- Semi-synthetic validation: keep real X and T, simulate review_score with a KNOWN planted effect
  (incl. a seller-level confounder), check which methods recover it.
- Method-by-assumption table: method | key assumptions | violated here? | estimate + CI |
  semi-synthetic accuracy -> go-to-method conclusion.

## Python 

| file | what it does |
|---|---|
| `prep.py` | Merges the raw Kaggle tables into one row per delivered order with a review. Writes `data/olist_clean.csv`. |
| `dag_baseline.ipynb` | Compares candidate DAGs, picks one (G_pruned), saves the adjustment set, runs the naive late vs. on-time comparison. |
| `propensity-score-matching.ipynb` | Propensity score matching (3 on-time matches per late order). Estimates the effect on late orders (ATT). |
| `eda.ipynb` | EDA; optional to run for analysis pipeline |
| `dml-meta-learners.ipynb` | DoWhy, EconML (DML, causal forest) and CausalML (S/T/X-learners) on olist_clean.csv; compares them with the naive gap and PSM, with CATE by distance, price and category. |

## data/

- `olist_clean.csv`: propensity-score-matching reads from this set to create scores.csv, pairs.csv, matched.csv, estimates.csv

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

## To reproduce:

1. Download the Kaggle dataset and unzip it into `final/data/archive/`.
2. From `final/`, run `python prep.py`. This writes `data/olist_clean.csv`.
3. Run the notebooks in `final/`, in this order: `dag_baseline.ipynb`, `propensity-score-matching.ipynb`, `dml-meta-learners.ipynb`. `eda.ipynb` is optional.