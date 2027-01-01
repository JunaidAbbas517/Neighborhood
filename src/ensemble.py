"""Combine saved models by greedy ensemble selection.

Selection starts with the best single model. Each step adds the model that lowers the log loss of the average
most, and models can be added repeatedly. It stops when no model helps. The weight of a model is the share of
steps in which it was added. The printed score is honest: weights are selected on four folds and scored on the fifth.

Example: python src/ensemble.py lgb_full xgb_full attn_seed0 --name final
"""
import argparse

import numpy as np

from common import OUT, folds, load, save_model_output, score

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("models", nargs="+", help="names of saved models")
p.add_argument("--name", required=True, help="name of the combined predictions")
p.add_argument("--max_steps", type=int, default=40)
args = p.parse_args()


def read(kind):
    proba = np.stack([np.load(OUT / f"{m}_{kind}.npy") for m in args.models])      # models x buildings x grades
    return proba / proba.sum(2, keepdims=True)


def log_loss(y, proba):
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1)).mean()


def select_weights(proba, y):
    losses = [log_loss(y, q) for q in proba]
    best = int(np.argmin(losses))
    counts = np.zeros(len(proba), int)
    counts[best], total, current = 1, proba[best].copy(), losses[best]
    for _ in range(args.max_steps):
        losses = [log_loss(y, (total + q) / (counts.sum() + 1)) for q in proba]
        best = int(np.argmin(losses))
        if losses[best] >= current - 1e-7:
            break
        counts[best], total, current = counts[best] + 1, total + proba[best], losses[best]
    return counts / counts.sum()


_, y, test = load()
oof, test_proba = read("oof"), read("test")
for name, q in zip(args.models, oof):
    print(f"{name:<20} micro F1 {score(y, q.argmax(1)):.5f}   log loss {log_loss(y, q):.5f}")

honest = np.zeros_like(oof[0])
for a, b in folds(y):
    honest[b] = np.tensordot(select_weights(oof[:, a], y[a]), oof[:, b], 1)
print(f"{args.name:<20} micro F1 {score(y, honest.argmax(1)):.5f}   log loss {log_loss(y, honest):.5f}")

weights = select_weights(oof, y)
print("weights:", {m: round(float(w), 3) for m, w in zip(args.models, weights)})
save_model_output(args.name, honest, np.tensordot(weights, test_proba, 1), test.building_id)
