# Final project: does a late delivery lower the review?

Treatment `late` (delivered after the promised date). Outcomes `review_score` (1–5) and `low_review` (≤ 2 stars).

## Python 

| file | what it does |
|---|---|
| `prep.py` | Merges the raw Kaggle tables into one row per delivered order with a review. Writes `data/olist_clean.csv`. |
| `dag_baseline.ipynb` | Compares candidate DAGs, picks one (G_pruned), saves the adjustment set, runs the naive late vs. on-time comparison. |
| `propensity-score-matching.ipynb` | Propensity score matching (3 on-time matches per late order). Estimates the effect on late orders (ATT). |
| `eda.ipynb` | EDA; optional to run for analysis pipeline |
| `olist_first_pass.ipynb` | Exploration only (first pass at OLS, IPW, DML). Not needed to reproduce results. |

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
