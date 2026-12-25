"""Predict a simulated rating of 1–3 at checkout. No private input is accepted."""
import argparse
import hashlib
import io
import json
import os
import urllib.request
import zipfile
from pathlib import Path
from chart import draw

for variable in ["OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"]:
    os.environ[variable] = "1"

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.tree import DecisionTreeClassifier

URL = "https://www.kaggle.com/api/v1/datasets/download/likithagedipudi/starbucks-customer-ordering-patterns?datasetVersionNumber=1"
DIGEST = "a63088f7e1663927fdd52df7a70ef9e2093bda7e06de17f0dd33f95ef4ef0247"
SOURCE = "starbucks_customer_ordering_patterns.csv"
SEED = 503
CATEGORICAL = ["order_channel", "store_location_type", "region", "drink_category",
               "day_of_week", "is_rewards_member", "order_ahead", "has_food_item"]
NUMERIC = ["cart_size", "num_customizations", "total_spend", "hour_sin", "hour_cos"]
FEATURES = CATEGORICAL + NUMERIC
TARGET = "customer_satisfaction"


def load_data(zip_path=None):
    if zip_path:
        archive = zip_path.read_bytes()
    else:
        with urllib.request.urlopen(URL, timeout=90) as response:
            archive = response.read(25_000_000)
    with zipfile.ZipFile(io.BytesIO(archive)) as z:
        if z.getinfo(SOURCE).file_size != 13_492_973:
            raise ValueError("Unexpected dataset size")
        raw = z.read(SOURCE)
    if hashlib.sha256(raw).hexdigest() != DIGEST:
        raise ValueError("Expected the public v1 simulation. Do not substitute another file.")
    columns = CATEGORICAL + NUMERIC[:3] + ["order_time", "order_date", "order_id", "customer_id", TARGET]
    df = pd.read_csv(io.BytesIO(raw), usecols=columns, parse_dates=["order_date"])
    if len(df) != 100_000 or not df.order_id.is_unique or df.isna().any().any():
        raise ValueError("Unexpected row count, duplicate keys or missing fields")
    if not df[TARGET].isin(range(1, 6)).all():
        raise ValueError("Unexpected rating")
    clock = pd.to_datetime(df.order_time, format="%H:%M")
    angle = (clock.dt.hour * 60 + clock.dt.minute) * (2 * np.pi / 1440)
    df["hour_sin"], df["hour_cos"] = np.sin(angle), np.cos(angle)
    df["low"] = (df[TARGET] <= 3).astype(int)
    return df


def split(df):
    # Exclude whole customers from all fitting and selection before splitting time.
    ids = np.sort(df.customer_id.unique())
    unseen = np.random.default_rng(SEED).permutation(ids)[:len(ids) // 5]
    held = df.customer_id.isin(unseen)
    final = df.order_date >= "2025-07-01"
    initial = df.order_date < "2025-01-01"
    parts = [df[mask] for mask in [~held & initial, ~held & ~initial & ~final,
                                   ~held & final, held & final]]
    train, valid, future, cold = parts
    if not train.order_date.max() < valid.order_date.min() <= valid.order_date.max() < future.order_date.min():
        raise ValueError("Overlapping time periods")
    if set(cold.customer_id).intersection(pd.concat(parts[:3]).customer_id):
        raise ValueError("Customer holdout contaminated")
    return parts


def candidates():
    transform = ColumnTransformer([
        ("factor", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL),
        ("continuous", StandardScaler(), NUMERIC)])
    models = {"Logistic": LogisticRegression(max_iter=500, random_state=SEED),
              "Tree": DecisionTreeClassifier(max_depth=5, min_samples_leaf=250, random_state=SEED),
              "Forest": RandomForestClassifier(n_estimators=150, min_samples_leaf=80,
                                                n_jobs=1, random_state=SEED)}
    from sklearn.base import clone
    return {name: make_pipeline(clone(transform), estimator) for name, estimator in models.items()}


def fit(model, df):
    return model.fit(df[FEATURES], df.low)


def probabilities(model, df):
    return model.predict_proba(df[FEATURES])[:, 1]


def queue(scores):
    # Seeded random tie breaks use no labels. The input order is fixed by the checksum.
    scores = np.asarray(scores, dtype=float)
    if scores.ndim != 1 or not np.isfinite(scores).all():
        raise ValueError("Expected a finite vector of scores")
    rng = np.random.default_rng(SEED)
    k = len(scores) // 10
    if k < 1:
        raise ValueError("A queue requires ten or more orders")
    pick = np.lexsort((rng.random(len(scores)), -scores))[:k]
    mask = np.zeros(len(scores), dtype=bool)
    mask[pick] = True
    return mask


def evaluate(df, scores):
    y = df.low.to_numpy()
    pick = queue(scores)
    return dict(n=len(y), customers=df.customer_id.nunique(), prevalence=float(y.mean()),
                auc=float(roc_auc_score(y, scores)), ap=float(average_precision_score(y, scores)),
                brier=float(brier_score_loss(y, scores)), selected=int(pick.sum()),
                hits=int(y[pick].sum()), precision=float(y[pick].mean()),
                recall=float(y[pick].sum()/y.sum()))


def channel_scores(development, sample):
    """Simple operational benchmark fit only on prior orders."""
    rates = development.groupby("order_channel").low.mean()
    return sample.order_channel.map(rates).fillna(development.low.mean()).to_numpy()


def uncertainty(df, scores, benchmark, reps=2000):
    """Cluster bootstrap for two fixed queues, paired by customer."""
    y = df.low.to_numpy()
    pick = queue(scores)
    alternative = queue(benchmark)
    codes = pd.factorize(df.customer_id)[0]
    totals = np.column_stack([np.bincount(codes, weights=w) for w in
                              (np.ones(len(df)), y, pick, pick * y, alternative, alternative * y)])
    rng = np.random.default_rng(SEED)
    diffs = []
    for _ in range(reps):
        sampled = totals[rng.integers(len(totals), size=len(totals))]
        n, events, selected, hits, other_n, other_hits = sampled.sum(axis=0)
        if selected and other_n:
            diffs.append([hits / selected - events / n, hits / selected - other_hits / other_n])
    return np.quantile(diffs, [.025, .975], axis=0).T.tolist()


def run(path):
    df = load_data(path)
    train, valid, future, cold = split(df)
    models = candidates()
    validation = {name: evaluate(valid, probabilities(fit(m, train), valid))
                  for name, m in models.items()}
    # Select on validation average precision only. Do not choose using the test sets.
    winner = max(validation, key=lambda name: validation[name]["ap"])
    development = pd.concat([train, valid])
    fitted = fit(models[winner], development)
    results = dict(seed=SEED, train=len(train), validation=validation, model=winner,
                   excluded_early_holdout=len(df)-sum(map(len, [train, valid, future, cold])))
    for label, test in [("future", future), ("unseen", cold)]:
        score = probabilities(fitted, test)
        result = evaluate(test, score)
        other = channel_scores(development, test)
        result["channel_only"] = evaluate(test, other)
        result["precision_gain_ci"], result["vs_channel_ci"] = uncertainty(test, score, other)
        result["baseline_brier"] = float(brier_score_loss(test.low, np.full(len(test), development.low.mean())))
        result["repeat_share"] = float(test.customer_id.isin(development.customer_id).mean())
        results[label] = result
    out = Path("results")
    out.mkdir(exist_ok=True)
    with (out/"metrics.json").open("w", encoding="utf-8", newline="\n") as stream:
        json.dump(results, stream, indent=2, allow_nan=False)
        stream.write("\n")
    (out/"queue.svg").write_text(draw(results), encoding="utf-8", newline="\n")
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--zip", type=Path, help="Optional path to the exact public v1 ZIP")
    run(p.parse_args().zip)
