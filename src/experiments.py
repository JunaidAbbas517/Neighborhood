"""The additional experiments of the report: simple baselines, fewer labeled buildings, and unseen districts.
Every result is printed and saved in outputs/experiments.json. All parts together take about an hour.

Example: python src/experiments.py baselines labels districts
"""
import argparse
import json

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, log_loss
from sklearn.model_selection import GroupKFold, train_test_split
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from common import CAT, DISTRICT, GEO, OUT, THREADS, folds, load
from features import add_encodings, build_features, encode

PARTS = ["baselines", "labels", "districts"]
p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("parts", nargs="*", default=PARTS, help=f"any of {', '.join(PARTS)} (default: all)")
args = p.parse_args()
if set(args.parts) - set(PARTS):
    p.error(f"unknown part, choose from {', '.join(PARTS)}")

COMMON = dict(objective="multiclass", num_class=3, learning_rate=0.05, bagging_freq=1, max_cat_to_onehot=12,
              verbose=-1, num_threads=THREADS, seed=0)
TUNED = dict(COMMON, num_leaves=154, min_child_samples=17, feature_fraction=0.599772, bagging_fraction=0.828336,
             lambda_l1=0.04042, lambda_l2=9.419618, path_smooth=22.343671, max_bin=1023, extra_trees=True)
# The original attributes keep plain settings: those tuned for our features make them worse.
PLAIN = dict(COMMON, num_leaves=127, min_child_samples=20, feature_fraction=0.5, bagging_fraction=0.8,
             lambda_l2=1.0, max_bin=255)
results = {}


def save(name, y, proba):
    results[name] = dict(micro_f1=float((proba.argmax(1) == y).mean()),
                         macro_f1=float(f1_score(y, proba.argmax(1), average="macro")),
                         f1_per_grade=f1_score(y, proba.argmax(1), average=None).round(4).tolist(),
                         log_loss=float(log_loss(y, proba)))
    print(name, results[name], flush=True)
    OUT.mkdir(exist_ok=True)
    (OUT / "experiments.json").write_text(json.dumps(results, indent=1))


def lightgbm_proba(Xa, ya, Xb, yb, params):
    fit = lgb.Dataset(Xa, ya)
    model = lgb.train(params, fit, 5000, valid_sets=[lgb.Dataset(Xb, yb, reference=fit)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    return model.predict(Xb, num_iteration=model.best_iteration)


train, y, test = load()
raw, _ = build_features(train, test, "raw")
X, _ = build_features(train, test, "full")

if "baselines" in args.parts:
    numeric = [c for c in raw if c not in CAT + GEO]
    codes = raw.assign(**{c: raw[c].cat.codes for c in CAT})
    one_hot = (OneHotEncoder(handle_unknown="ignore", min_frequency=5), CAT + GEO)
    baselines = {
        "logistic regression": (raw, lambda: make_pipeline(
            make_column_transformer(one_hot, (StandardScaler(), numeric)), LogisticRegression(max_iter=300))),
        "random forest": (codes, lambda: RandomForestClassifier(
            500, min_samples_leaf=3, n_jobs=THREADS, random_state=0))}
    for name, (table, make_model) in baselines.items():
        proba = np.zeros((len(y), 3))
        for a, b in folds(y):
            proba[b] = make_model().fit(table.iloc[a], y[a]).predict_proba(table.iloc[b])
        save(name, y, proba)

if "labels" in args.parts:      # only part of the training buildings of the first fold is labeled
    a, b = folds(y)[0]
    for share in (0.01, 0.03, 0.1, 0.3, 1.0):
        s = a if share == 1 else train_test_split(a, train_size=share, stratify=y[a], random_state=0)[0]
        Xa, (Xb,) = add_encodings(X.iloc[s], y[s], [X.iloc[b]])
        save(f"{share:.0%} of labels, all features", y[b], lightgbm_proba(Xa, y[s], Xb, y[b], TUNED))
        save(f"{share:.0%} of labels, original attributes", y[b],
             lightgbm_proba(raw.iloc[s], y[s], raw.iloc[b], y[b], PLAIN))

if "districts" in args.parts:   # complete districts are held out
    district = train[DISTRICT].to_numpy()
    names = ["original attributes", "label-free features", "all features"]
    proba = {n: np.zeros((len(y), 3)) for n in names}
    for a, b in GroupKFold(5).split(X, y, district):
        # The inner split holds out districts too, so training rows are encoded like rows of an unseen district.
        inner = pd.concat([encode(X.iloc[a[i]], y[a[i]], X.iloc[a[j]])
                           for i, j in GroupKFold(5).split(a, y[a], district[a])])
        Xa = pd.concat([X.iloc[a], inner.loc[X.index[a]]], axis=1)
        Xb = pd.concat([X.iloc[b], encode(X.iloc[a], y[a], X.iloc[b])], axis=1)
        proba[names[0]][b] = lightgbm_proba(raw.iloc[a], y[a], raw.iloc[b], y[b], PLAIN)
        proba[names[1]][b] = lightgbm_proba(X.iloc[a], y[a], X.iloc[b], y[b], TUNED)
        proba[names[2]][b] = lightgbm_proba(Xa, y[a], Xb, y[b], TUNED)
    for n in names:
        save(f"unseen districts, {n}", y, proba[n])
