"""Train CatBoost with five-fold cross-validation. It is compared with the other models in the report, but it is
not part of the final ensemble. The area identifiers are also given as categories.

Example: python src/train_cat.py --name cat_full --seed 7
"""
import argparse

import numpy as np
from catboost import CatBoostClassifier, Pool

from common import CAT, GEO, N_FOLDS, THREADS, FoldLogger, folds, load, save_model_output, score
from features import add_encodings, build_features, encoding_names

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="name of the saved predictions")
p.add_argument("--features", default="full", choices=["raw", "basic", "full"])
p.add_argument("--encoding", default="pairs", choices=["none", "area", "pairs", "fine"])
p.add_argument("--m", type=float, default=40.0, help="smoothing strength of the damage encodings")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--patience", type=int, default=300, help="stop after this many rounds without improvement")
p.add_argument("--n_folds", type=int, default=N_FOLDS, help="fewer folds for a quick test; nothing is saved")
p.add_argument("--cpu", action="store_true", help="train without a GPU (slow)")
args = p.parse_args()

train, y, test = load()
X, X_test = build_features(train, test, args.features)
for part in (X, X_test):
    for c in CAT:
        part[c] = part[c].astype(str)
    for g in GEO:
        part[f"{g}_cat"] = part[g].astype(str)
categories = CAT + [f"{g}_cat" for g in GEO]

oof, test_proba = np.zeros((len(X), 3)), np.zeros((len(X_test), 3))
log = FoldLogger(args.name, X.shape[1] + len(encoding_names(args.encoding)), args.n_folds)
for a, b in folds(y)[:args.n_folds]:
    log.start(show_bar=False)       # CatBoost prints its own progress
    Xa, (Xb, Xt) = add_encodings(X.iloc[a], y[a], [X.iloc[b], X_test], args.encoding, args.m)
    model = CatBoostClassifier(loss_function="MultiClass", iterations=20000, learning_rate=0.08, depth=8,
                               l2_leaf_reg=3.0, border_count=254, task_type="CPU" if args.cpu else "GPU",
                               random_seed=args.seed, od_type="Iter", od_wait=args.patience, verbose=500,
                               thread_count=THREADS, allow_writing_files=False)
    model.fit(Pool(Xa, y[a], cat_features=categories), eval_set=Pool(Xb, y[b], cat_features=categories),
              use_best_model=True)
    oof[b] = model.predict_proba(Pool(Xb, cat_features=categories))
    test_proba += model.predict_proba(Pool(Xt, cat_features=categories)) / N_FOLDS
    log.end(score(y[b], oof[b].argmax(1)), model.get_best_iteration())

if args.n_folds == N_FOLDS:
    log.finish(score(y, oof.argmax(1)))
    save_model_output(args.name, oof, test_proba, test.building_id)
