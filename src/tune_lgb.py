"""Search LightGBM settings and the smoothing strength m with Optuna.

The search minimizes the log loss of the first fold. Confirm the best settings on all folds with train_lgb.py.

Example: python src/tune_lgb.py --minutes 60
"""
import argparse

import lightgbm as lgb
import optuna

from common import THREADS, folds, load, score
from features import add_encodings, build_features

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--minutes", type=float, default=60)
args = p.parse_args()

train, y, test = load()
X, _ = build_features(train, test, "basic")
a, b = folds(y)[0]
encoded = {}


def objective(trial):
    key = (trial.suggest_categorical("m", [5.0, 10.0, 20.0, 40.0]), trial.suggest_categorical("inner_folds", [5, 10]))
    if key not in encoded:
        encoded[key] = add_encodings(X.iloc[a], y[a], [X.iloc[b]], "pairs", m=key[0], n_splits=key[1])
    Xa, (Xb,) = encoded[key]
    params = dict(objective="multiclass", num_class=3, learning_rate=0.05, bagging_freq=1, max_cat_to_onehot=12,
                  verbose=-1, num_threads=THREADS, seed=0,
                  num_leaves=trial.suggest_int("num_leaves", 31, 511, log=True),
                  min_child_samples=trial.suggest_int("min_child_samples", 5, 200, log=True),
                  feature_fraction=trial.suggest_float("feature_fraction", 0.2, 0.8),
                  bagging_fraction=trial.suggest_float("bagging_fraction", 0.5, 1.0),
                  lambda_l2=trial.suggest_float("lambda_l2", 0.1, 30, log=True),
                  lambda_l1=trial.suggest_float("lambda_l1", 1e-3, 5, log=True),
                  path_smooth=trial.suggest_float("path_smooth", 0.0, 50.0),
                  max_bin=trial.suggest_categorical("max_bin", [255, 1023]),
                  extra_trees=trial.suggest_categorical("extra_trees", [False, True]))
    fit = lgb.Dataset(Xa, y[a])
    model = lgb.train(params, fit, 5000, valid_sets=[lgb.Dataset(Xb, y[b], reference=fit)],
                      callbacks=[lgb.early_stopping(100, verbose=False)])
    trial.set_user_attr("f1", float(score(y[b], model.predict(Xb, num_iteration=model.best_iteration).argmax(1))))
    return model.best_score["valid_0"]["multi_logloss"]


def report(study, trial):
    print(f"trial {trial.number}: log loss {trial.value:.5f}, micro F1 {trial.user_attrs['f1']:.5f}, "
          f"best {study.best_value:.5f}, {trial.params}", flush=True)


optuna.logging.set_verbosity(optuna.logging.WARNING)
study = optuna.create_study(direction="minimize", sampler=optuna.samplers.TPESampler(seed=0))
study.enqueue_trial(dict(m=20.0, inner_folds=5, num_leaves=127, min_child_samples=20, feature_fraction=0.5,
                         bagging_fraction=0.8, lambda_l2=1.0, lambda_l1=1e-3, path_smooth=0.0, max_bin=255,
                         extra_trees=False))        # start with the plain settings
study.optimize(objective, timeout=args.minutes * 60, callbacks=[report])
print("best settings:", study.best_params)
