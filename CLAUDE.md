# CLAUDE.md -- Causal Models final project (Olist)

## Project
Causal question: does a late delivery cause worse customer reviews?
- Data: Olist Brazilian e-commerce (Kaggle `olistbr/brazilian-ecommerce`), 94,010 delivered orders with a review; 89,025 after dropping pre-delivery reviews (see Data decisions).
- Treatment: `late` (delivered after the estimated date). Secondary: `days_late` (continuous).
- Outcome: `review_score` (1-5, treated as continuous).
- Confounders: est_lead_days, price, freight, n_items, weight, n_sellers, distance_km, same_state,
  category, customer_state, seller_state, month, year.
- Deliverables (due Dec 8): 12-minute talk + PPT + HTML export of the notebook.
- Grading goal: validate the causal estimates, question each method's assumptions given this data,
  and conclude which methods are our "go-to" methods.

## Files
- `final/olist_first_pass.ipynb` -- Sabayna's first pass (merge, OLS, IPW, DML, placebo, CATE by distance).
  Do NOT edit it; it's a teammate's file. Copy code from it instead.
- `final/cam_eda.ipynb` -- Cam's EDA (same merge + extra columns: seller_id, days_late,
  review_before_delivery, n_reviews).
- `final/prep.py` -- `load_analysis_data(drop_pre_delivery_reviews=True)`; `python final/prep.py` writes the
  cleaned CSVs and README to `final/data/`.
- Raw data loads via kagglehub (cached outside the repo). Never commit the raw Kaggle files.
  The three cleaned CSVs in `final/data/` (built by `prep.py`) ARE committed; rerun `prep.py` and recommit if they change.

## Environment (Windows)
- PowerShell. Repo path has spaces -> always quote paths.
- Venv outside OneDrive: `C:\Users\camiz\.venvs\olist`.
- Run a notebook headless and save outputs:
  `jupyter nbconvert --to notebook --execute --inplace final/<name>.ipynb`
- Laptop: 16GB RAM, RTX 3050 6GB. Analysis is CPU (pandas/sklearn/EconML); keep models light
  (HistGradientBoosting, max_iter ~150) so notebooks run in minutes.

## Git
- Own new work (files Cam creates) can be pushed to main.
- Changes to a teammate's code or files go on a `cam/...` branch and a pull request, so they can review.
- Small, descriptive commits.

## Data decisions
- Drop reviews created before delivery (lateness cannot cause a review written before the order arrived).
- `low_review` = 1 if `review_score` <= 2.
- Identify customers with `customer_unique_id`, not `customer_id` (`customer_id` is per order).
- `final/data/olist_clean.csv` is the main dataset for all effect estimates.
- `final/data/olist_dev_sample.csv` is for fast prototyping only.
- `final/data/olist_balanced.csv` is for visuals and prototyping only, never effect estimates without reweighting.
- All three files are built by `python final/prep.py` (seed 42); see `final/data/README.md`.

## Conventions
- Annotate code with short comments explaining what each step does and why; no long comment blocks.
- Put a GPU-availability check at the top of notebooks (it's fine that it's unused).
- Use pandas-version-safe code (e.g. `dt.to_period('M')`, not `resample('M')`).
- Every estimate gets a confidence interval (bootstrap if the method has none built in).
- State assumptions and flag uncertainty; don't overstate results.

## Open analysis tasks (roadmap)
Team assignments:
- **Minhae -- DAG + naive baseline.** Draw the causal DAG; naive late vs. on-time difference as the baseline.
- **Oliver -- PSM.** Propensity score matching (balance check, CI).
- **Sabayna -- DML / meta-learners.** DML; meta-learners (S/T/X) for CATE, compared with DML CATE by distance.
- **Cam -- data cleaning + EDA + standardized datasets.** Run cam_eda.ipynb and fill in its section 9 notes;
  maintain `final/prep.py` and `final/data/`. The timing decision is made (see Data decisions); rerun
  estimates with `drop_pre_delivery_reviews=False` as a robustness check.

Shared (not yet assigned):
- Clustered standard errors by seller and by `customer_unique_id` (OLS) -- compare CI width to HC1.
- Bootstrap CI for IPW; check weight extremes / trimming.
- Sensitivity to unobserved confounding: DoWhy `add_unobserved_common_cause` refuter and/or E-values.
- Semi-synthetic validation: keep real X and T, simulate review_score with a KNOWN planted effect
  (incl. a seller-level confounder), check which methods recover it.
- Method-by-assumption table: method | key assumptions | violated here? | estimate + CI |
  semi-synthetic accuracy -> go-to-method conclusion.
