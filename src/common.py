"""Paths, data loading, cross-validation folds, scoring and progress output shared by all scripts."""
import os
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "Dataset"
OUT = ROOT / "outputs"          # predicted probabilities of every model (created when needed)
SUB = ROOT / "submissions"      # files in the submission format (created when needed)

SEED = 42
N_FOLDS = 5
THREADS = os.cpu_count()

# The three nested areas, from largest to smallest: region, district and ward.
REGION, DISTRICT, WARD = GEO = ["geo_level_1_id", "geo_level_2_id", "geo_level_3_id"]
CAT = ["land_surface_condition", "foundation_type", "roof_type", "ground_floor_type",
       "other_floor_type", "position", "plan_configuration", "legal_ownership_status"]


def load():
    """Return the training attributes, the damage grades as 0/1/2, and the test attributes."""
    train = pd.read_csv(DATA / "train_values.csv")
    labels = pd.read_csv(DATA / "train_labels.csv")
    test = pd.read_csv(DATA / "test_values.csv")
    assert (train.building_id == labels.building_id).all(), "training values and labels are not in the same order"
    return train, labels.damage_grade.values - 1, test


def folds(y):
    """The fixed stratified folds that all models share, so that their predictions can be combined."""
    return list(StratifiedKFold(N_FOLDS, shuffle=True, random_state=SEED).split(np.zeros(len(y)), y))


def score(y, pred):
    return f1_score(y, pred, average="micro")


def save_model_output(name, oof, test, test_ids):
    """Save the out-of-fold and test probabilities, and the predicted test grades as a submission file."""
    OUT.mkdir(exist_ok=True)
    SUB.mkdir(exist_ok=True)
    np.save(OUT / f"{name}_oof.npy", oof)
    np.save(OUT / f"{name}_test.npy", test)
    grades = pd.DataFrame({"building_id": test_ids, "damage_grade": test.argmax(1) + 1})
    grades.to_csv(SUB / f"{name}.csv", index=False)
    print(f"saved outputs/{name}_*.npy and submissions/{name}.csv")


def format_time(seconds):
    return f"{int(seconds) // 60}m{int(seconds) % 60:02d}s"


class FoldLogger:
    """Progress bar while a fold trains, one result row when it ends, and the estimated time left."""

    def __init__(self, name, n_features, n_folds=N_FOLDS):
        self.n_folds, self.start_time, self.scores, self.bar = n_folds, time.time(), [], None
        print(f"\n{name}: {n_features} features, {n_folds} of {N_FOLDS} folds")
        print(f"{'fold':>5} {'micro F1':>9} {'rounds':>7} {'time':>8} {'mean F1':>9} {'left':>8}")

    def start(self, show_bar=True):
        self.fold_time, self.best, self.best_round = time.time(), np.inf, 0
        self.bar = tqdm(unit="round", leave=False, bar_format="{desc}") if show_bar else None

    def tick(self, i, val_loss, every=10):
        """Call once per training round with the validation log loss."""
        if val_loss < self.best:
            self.best, self.best_round = val_loss, i
        if i % every == 0:
            self.bar.set_description_str(f"round {i}: log loss {val_loss:.4f}, best {self.best:.4f} (round {self.best_round})")

    def end(self, f1, rounds):
        if self.bar is not None:
            self.bar.close()
        self.scores.append(f1)
        done, now = len(self.scores), time.time()
        left = (now - self.start_time) / done * (self.n_folds - done)
        print(f"{done:>5} {f1:>9.5f} {rounds:>7} {format_time(now - self.fold_time):>8} "
              f"{np.mean(self.scores):>9.5f} {format_time(left):>8}", flush=True)

    def finish(self, cv):
        print(f"cross-validation micro F1 {cv:.5f} (standard deviation over folds {np.std(self.scores):.5f})")
