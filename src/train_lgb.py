"""Train LightGBM with five-fold cross-validation. The default settings are the tuned ones from the report.

Example: python src/train_lgb.py --name lgb_full --refit 3
"""
import argparse

import lightgbm as lgb
import numpy as np

from common import N_FOLDS, THREADS, FoldLogger, folds, load, save_model_output, score
from features import add_encodings, build_features, encoding_names

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="name of the saved predictions")
p.add_argument("--features", default="full", choices=["raw", "basic", "full"])
p.add_argument("--encoding", default="pairs", choices=["none", "area", "pairs", "fine"])
p.add_argument("--m", type=float, default=40.0, help="smoothing strength of the damage encodings")
p.add_argument("--untuned", action="store_true", help="use plain settings instead of the tuned ones")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--patience", type=int, default=200, help="stop after this many rounds without improvement")
p.add_argument("--refit", type=int, default=0, help="predict the test data with N models trained on all labels")
p.add_argument("--n_folds", type=int, default=N_FOLDS, help="fewer folds for a quick test; nothing is saved")
args = p.parse_args()

TUNED = dict(num_leaves=154, min_child_samples=17, feature_fraction=0.599772, bagging_fraction=0.828336,
             lambda_l1=0.04042, lambda_l2=9.419618, path_smooth=22.343671, max_bin=1023, extra_trees=True)
PLAIN = dict(num_leaves=127, min_child_samples=20, feature_fraction=0.5, bagging_fraction=0.8, lambda_l2=1.0,
             max_bin=255)
params = dict(objective="multiclass", num_class=3, learning_rate=0.05, bagging_freq=1, max_cat_to_onehot=12,
              verbose=-1, num_threads=THREADS, seed=args.seed, **(PLAIN if args.untuned else TUNED))

train, y, test = load()
X, X_test = build_features(train, test, args.features)
oof, test_proba, rounds = np.zeros((len(X), 3)), np.zeros((len(X_test), 3)), []
log = FoldLogger(args.name, X.shape[1] + len(encoding_names(args.encoding)), args.n_folds)
for a, b in folds(y)[:args.n_folds]:
    log.start()
    Xa, (Xb, Xt) = add_encodings(X.iloc[a], y[a], [X.iloc[b], X_test], args.encoding, args.m)
    fit = lgb.Dataset(Xa, y[a])
    model = lgb.train(params, fit, 10000, valid_sets=[lgb.Dataset(Xb, y[b], reference=fit)],
                      callbacks=[lgb.early_stopping(args.patience, verbose=False),
                                 lambda env: log.tick(env.iteration, env.evaluation_result_list[0][2])])
    oof[b] = model.predict(Xb, num_iteration=model.best_iteration)
    test_proba += model.predict(Xt, num_iteration=model.best_iteration) / N_FOLDS
    rounds.append(model.best_iteration)
    log.end(score(y[b], oof[b].argmax(1)), model.best_iteration)

if args.n_folds == N_FOLDS:
    log.finish(score(y, oof.argmax(1)))
    if args.refit:
        # No validation part is left for early stopping: use 15% more rounds than in cross-validation.
        Xa, (Xt,) = add_encodings(X, y, [X_test], args.encoding, args.m)
        n_rounds = int(np.mean(rounds) * 1.15)
        test_proba = np.zeros((len(X_test), 3))
        for i in range(args.refit):
            print(f"training on all labels, model {i + 1} of {args.refit}, {n_rounds} rounds", flush=True)
            model = lgb.train({**params, "seed": args.seed + i}, lgb.Dataset(Xa, y), n_rounds)
            test_proba += model.predict(Xt) / args.refit
    save_model_output(args.name, oof, test_proba, test.building_id)
