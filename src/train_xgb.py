"""Train XGBoost with five-fold cross-validation. The default settings are the ones from the report.

Example: python src/train_xgb.py --name xgb_full --refit 3
"""
import argparse

import numpy as np
import xgboost as xgb

from common import N_FOLDS, FoldLogger, folds, load, save_model_output, score
from features import add_encodings, build_features, encoding_names

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="name of the saved predictions")
p.add_argument("--features", default="full", choices=["raw", "basic", "full"])
p.add_argument("--encoding", default="pairs", choices=["none", "area", "pairs", "fine"])
p.add_argument("--m", type=float, default=40.0, help="smoothing strength of the damage encodings")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--patience", type=int, default=300, help="stop after this many rounds without improvement")
p.add_argument("--refit", type=int, default=0, help="predict the test data with N models trained on all labels")
p.add_argument("--n_folds", type=int, default=N_FOLDS, help="fewer folds for a quick test; nothing is saved")
p.add_argument("--cpu", action="store_true", help="train without a GPU (slow)")
args = p.parse_args()

params = dict(objective="multi:softprob", num_class=3, eval_metric="mlogloss", tree_method="hist",
              device="cpu" if args.cpu else "cuda", learning_rate=0.03, max_depth=9, min_child_weight=10,
              subsample=0.8, colsample_bytree=0.5, colsample_bynode=0.5, reg_lambda=10, max_bin=1024,
              max_cat_to_onehot=12, seed=args.seed)


class Progress(xgb.callback.TrainingCallback):
    def after_iteration(self, model, epoch, evals_log):
        log.tick(epoch, evals_log["val"]["mlogloss"][-1])
        return False


def matrix(X, y=None):
    return xgb.DMatrix(X, y, enable_categorical=True)


train, y, test = load()
X, X_test = build_features(train, test, args.features)
oof, test_proba, rounds = np.zeros((len(X), 3)), np.zeros((len(X_test), 3)), []
log = FoldLogger(args.name, X.shape[1] + len(encoding_names(args.encoding)), args.n_folds)
for a, b in folds(y)[:args.n_folds]:
    log.start()
    Xa, (Xb, Xt) = add_encodings(X.iloc[a], y[a], [X.iloc[b], X_test], args.encoding, args.m)
    val = matrix(Xb, y[b])
    model = xgb.train(params, matrix(Xa, y[a]), 20000, evals=[(val, "val")], early_stopping_rounds=args.patience,
                      verbose_eval=False, callbacks=[Progress()])
    best = (0, model.best_iteration + 1)
    oof[b] = model.predict(val, iteration_range=best)
    test_proba += model.predict(matrix(Xt), iteration_range=best) / N_FOLDS
    rounds.append(model.best_iteration)
    log.end(score(y[b], oof[b].argmax(1)), model.best_iteration)

if args.n_folds == N_FOLDS:
    log.finish(score(y, oof.argmax(1)))
    if args.refit:
        # No validation part is left for early stopping: use 15% more rounds than in cross-validation.
        Xa, (Xt,) = add_encodings(X, y, [X_test], args.encoding, args.m)
        full, n_rounds = matrix(Xa, y), int(np.mean(rounds) * 1.15)
        test_proba = np.zeros((len(X_test), 3))
        for i in range(args.refit):
            print(f"training on all labels, model {i + 1} of {args.refit}, {n_rounds} rounds", flush=True)
            test_proba += xgb.train({**params, "seed": args.seed + i}, full, n_rounds).predict(matrix(Xt)) / args.refit
    save_model_output(args.name, oof, test_proba, test.building_id)
