"""Build the cleaned Olist analysis datasets.

Usage (from the repo root):  python final/prep.py
Import:                      from prep import load_analysis_data
Merge and features are copied from final/cam_eda.ipynb (which copies olist_first_pass.ipynb).
"""
import os
from pathlib import Path

import numpy as np
import pandas as pd

SEED = 42                                   # fixed seed for every random sample
DEV_N = 10_000                              # rows in the dev sample
OUT_DIR = Path(__file__).resolve().parent / 'data'


def _haversine(lat1, lon1, lat2, lon2):
    """Great-circle distance in km between two lat/lng points (degrees)."""
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 6371 * 2 * np.arcsin(np.sqrt(a))


def _data_dir():
    """Use OLIST_DIR if set, otherwise download via kagglehub (cached outside the repo)."""
    d = os.environ.get('OLIST_DIR')
    if not d:
        import kagglehub
        d = kagglehub.dataset_download('olistbr/brazilian-ecommerce')
    return Path(d)


def load_analysis_data(drop_pre_delivery_reviews=True):
    """Return one row per delivered order with a review, plus treatment, outcomes and confounders.

    The row-count funnel is printed and also stored in df.attrs['funnel'].
    Set drop_pre_delivery_reviews=False to keep reviews written before delivery (robustness check).
    """
    d = _data_dir()
    funnel = []

    def step(label, frame):
        # record and print the row count after each filtering/joining step
        funnel.append((label, len(frame)))
        print(f'{label:<58s}{len(frame):>9,}')
        return frame

    # ---- load raw tables
    orders = pd.read_csv(d / 'olist_orders_dataset.csv',
                         parse_dates=['order_purchase_timestamp', 'order_delivered_customer_date',
                                      'order_estimated_delivery_date'])
    items = pd.read_csv(d / 'olist_order_items_dataset.csv')
    prods = pd.read_csv(d / 'olist_products_dataset.csv')
    trans = pd.read_csv(d / 'product_category_name_translation.csv')
    reviews = pd.read_csv(d / 'olist_order_reviews_dataset.csv',
                          parse_dates=['review_creation_date', 'review_answer_timestamp'])
    cust = pd.read_csv(d / 'olist_customers_dataset.csv')
    sellers = pd.read_csv(d / 'olist_sellers_dataset.csv')
    # mean lat/lng per zip-code prefix (geolocation has many rows per prefix)
    geo = (pd.read_csv(d / 'olist_geolocation_dataset.csv')
             .groupby('geolocation_zip_code_prefix')[['geolocation_lat', 'geolocation_lng']].mean())

    print('Row counts after each step:')
    step('All orders', orders)
    orders = step('Delivered orders only', orders[orders.order_status == 'delivered'])
    orders = step('  with a delivery date', orders.dropna(subset=['order_delivered_customer_date']))

    # ---- item level -> order level (category = first item's category; weight/price/freight summed)
    items = (items.merge(prods, on='product_id', how='left')
                  .merge(trans, on='product_category_name', how='left')
                  .merge(sellers, on='seller_id', how='left'))
    order_items = items.groupby('order_id').agg(
        price=('price', 'sum'), freight=('freight_value', 'sum'), n_items=('order_item_id', 'max'),
        weight=('product_weight_g', 'sum'), category=('product_category_name_english', 'first'),
        seller_zip=('seller_zip_code_prefix', 'first'), seller_state=('seller_state', 'first'),
        seller_id=('seller_id', 'first'), n_sellers=('seller_id', 'nunique')).reset_index()

    # ---- orders with several reviews: average the score, keep the earliest review date
    review_agg = reviews.groupby('order_id').agg(
        review_score=('review_score', 'mean'),
        review_created=('review_creation_date', 'min')).reset_index()

    # ---- join everything (inner joins drop orders missing items/review/customer)
    df = step('  joined to order items', orders.merge(order_items, on='order_id'))
    df = step('  joined to a review', df.merge(review_agg, on='order_id'))
    df = step('  joined to customers', df.merge(cust, on='customer_id'))
    df = (df.join(geo.add_prefix('c_'), on='customer_zip_code_prefix')
            .join(geo.add_prefix('s_'), on='seller_zip'))

    # ---- treatment, outcomes, confounders
    df['distance_km'] = _haversine(df.c_geolocation_lat, df.c_geolocation_lng,
                                   df.s_geolocation_lat, df.s_geolocation_lng)
    df['late'] = (df.order_delivered_customer_date > df.order_estimated_delivery_date).astype(int)
    # continuous treatment: negative = arrived early
    df['days_late'] = (df.order_delivered_customer_date
                       - df.order_estimated_delivery_date).dt.total_seconds() / 86400
    df['low_review'] = (df.review_score <= 2).astype(int)
    df['est_lead_days'] = (df.order_estimated_delivery_date
                           - df.order_purchase_timestamp).dt.total_seconds() / 86400
    df['month'] = df.order_purchase_timestamp.dt.month
    df['year'] = df.order_purchase_timestamp.dt.year
    df['same_state'] = (df.customer_state == df.seller_state).astype(int)
    # review_created is date-only, so compare it with the delivery DATE (not the timestamp)
    df['review_before_delivery'] = (df.review_created
                                    < df.order_delivered_customer_date.dt.normalize()).astype(int)

    # ---- drop rows missing key fields (same rule as the EDA notebook)
    df = step('  complete on key fields',
              df.dropna(subset=['review_score', 'price', 'freight', 'weight', 'distance_km', 'category']))

    # ---- timing: a review written before delivery cannot be caused by the delivery
    if drop_pre_delivery_reviews:
        df = step('  review created on/after delivery date', df[df.review_before_delivery == 0])

    cols = ['order_id', 'customer_unique_id', 'seller_id',                      # ids
            'late', 'days_late',                                                # treatment
            'review_score', 'low_review',                                       # outcomes
            'est_lead_days', 'price', 'freight', 'n_items', 'weight', 'n_sellers',
            'distance_km', 'same_state', 'category', 'customer_state', 'seller_state',
            'month', 'year',                                                    # confounders
            'order_purchase_timestamp', 'review_before_delivery']               # time / timing flag
    df = df[cols].reset_index(drop=True)
    df.attrs['funnel'] = funnel
    print(f'Final: {len(df):,} orders | late share {df.late.mean():.1%}')
    return df


def make_dev_sample(df, n=DEV_N):
    """Random sample of n rows, stratified on late so the late ratio matches the full data."""
    n_late = round(n * df.late.mean())
    late = df[df.late == 1].sample(n_late, random_state=SEED)
    ontime = df[df.late == 0].sample(n - n_late, random_state=SEED)
    return pd.concat([late, ontime]).sort_index()


def make_balanced(df):
    """All late orders plus an equal number of randomly sampled on-time orders."""
    late = df[df.late == 1]
    ontime = df[df.late == 0].sample(len(late), random_state=SEED)
    return pd.concat([late, ontime]).sort_index()


DICTIONARY = [
    ('order_id', 'id', 'Olist order id (unique per row).'),
    ('customer_unique_id', 'id', 'The real person. Use this for customers; `customer_id` is issued per order.'),
    ('seller_id', 'id', "Seller of the order's first item (for orders with several sellers). Cluster variable."),
    ('late', 'treatment', '1 if delivered after the estimated delivery date, else 0.'),
    ('days_late', 'treatment', 'Delivery date minus estimated date, in days (negative = early).'),
    ('review_score', 'outcome', 'Review stars, 1-5. Orders with several reviews: mean score (can be e.g. 4.5).'),
    ('low_review', 'outcome', '1 if review_score <= 2, else 0.'),
    ('est_lead_days', 'confounder', 'Estimated delivery date minus purchase date, in days.'),
    ('price', 'confounder', 'Sum of item prices in the order (BRL).'),
    ('freight', 'confounder', 'Sum of freight values in the order (BRL).'),
    ('n_items', 'confounder', 'Number of items in the order.'),
    ('weight', 'confounder', 'Total product weight in grams.'),
    ('n_sellers', 'confounder', 'Number of distinct sellers in the order.'),
    ('distance_km', 'confounder', 'Haversine distance between seller and customer zip-code centroids.'),
    ('same_state', 'confounder', '1 if customer and seller are in the same state.'),
    ('category', 'confounder', "English product category of the order's first item."),
    ('customer_state', 'confounder', 'Customer state.'),
    ('seller_state', 'confounder', "State of the order's first seller."),
    ('month', 'confounder', 'Purchase month (1-12).'),
    ('year', 'confounder', 'Purchase year.'),
    ('order_purchase_timestamp', 'time', 'Purchase timestamp (parse with `parse_dates` when reading the CSV).'),
    ('review_before_delivery', 'flag', '1 if the earliest review predates delivery. Always 0 in these files; '
                                       'varies only if `drop_pre_delivery_reviews=False`.'),
]


def write_readme(df, files):
    """Write final/data/README.md with the data dictionary, funnel and per-file stats."""
    funnel = df.attrs['funnel']
    n_ontime_clean = int((df.late == 0).sum())
    n_ontime_bal = int((files['olist_balanced.csv'].late == 0).sum())
    lines = ['# Olist analysis data', '',
             'Generated by `python final/prep.py` (random seed 42). Do not edit by hand; rerun the script.',
             'The CSVs are committed so teammates do not need to rebuild them; rerun the script after any change.', '',
             '## Data dictionary', '', '| column | role | description |', '|---|---|---|']
    lines += [f'| `{c}` | {r} | {t} |' for c, r, t in DICTIONARY]
    lines += ['', '## Row-count funnel (olist_clean.csv)', '', '| step | rows |', '|---|---:|']
    lines += [f'| {label.strip()} | {n:,} |' for label, n in funnel]
    lines += ['', '## Files', '', '| file | rows | late | late ratio | use for |', '|---|---:|---:|---:|---|']
    use = {'olist_clean.csv': 'Main dataset. All effect estimates.',
           'olist_dev_sample.csv': 'Fast prototyping only.',
           'olist_balanced.csv': 'Visuals and prototyping only. Never effect estimates without reweighting.'}
    for name, f in files.items():
        lines.append(f'| `{name}` | {len(f):,} | {int(f.late.sum()):,} | {f.late.mean():.1%} | {use[name]} |')
    lines += ['', '## When to use each file', '',
              '- **`olist_clean.csv`**: the full cleaned data. Use it for every effect estimate, CI, '
              'refutation and robustness check reported in the talk or notebook.',
              f'- **`olist_dev_sample.csv`**: {DEV_N:,} random rows, stratified on `late` so the late ratio '
              'matches the full data. Use it to debug and prototype quickly, then rerun on the full file. '
              'Estimates from it are noisier.',
              '- **`olist_balanced.csv`**: every late order plus an equal number of random on-time orders '
              '(50% late). Use it for plots and quick prototypes where you want enough late orders to see.', '',
              '## Warning: the balanced file',
              '', f'`olist_balanced.csv` is {files["olist_balanced.csv"].late.mean():.0%} late, but the real '
              f'late share is {df.late.mean():.1%}. **Do not use it for effect estimates without reweighting.** '
              'Propensity scores, marginal means, IPW weights and population-level effects (ATE) all depend on '
              'the real share of late orders and will be distorted. If you must estimate on it, weight each '
              f'on-time order by {n_ontime_clean:,} / {n_ontime_bal:,} = {n_ontime_clean / n_ontime_bal:.2f} '
              '(late orders get weight 1) to recover the full-data mix.',
              '', '## Notes', '',
              '- Reviews created before delivery are dropped by default (they cannot be caused by the delivery). '
              'For orders with several reviews the earliest review date decides.',
              '- `category`, `seller_id` and `seller_state` come from the order\'s first item, so multi-item or '
              'multi-seller orders are labelled by that item only.',
              '- `review_score` is treated as continuous; orders with several reviews can have fractional scores.']
    (OUT_DIR / 'README.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')


def main():
    df = load_analysis_data()
    OUT_DIR.mkdir(exist_ok=True)
    files = {'olist_clean.csv': df,
             'olist_dev_sample.csv': make_dev_sample(df),
             'olist_balanced.csv': make_balanced(df)}
    for name, f in files.items():
        f.to_csv(OUT_DIR / name, index=False)
        print(f'Wrote {name}: {len(f):,} rows, late ratio {f.late.mean():.1%}')
    write_readme(df, files)
    print('Wrote README.md')


if __name__ == '__main__':
    main()
