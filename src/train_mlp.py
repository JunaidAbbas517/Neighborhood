"""Train a multilayer perceptron with five-fold cross-validation. It is compared with the other models in the
report, but it is not part of the final ensemble. Each fold averages three networks with different seeds.

Example: python src/train_mlp.py --name mlp_full
"""
import argparse
import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer

from common import CAT, GEO, N_FOLDS, FoldLogger, folds, load, save_model_output, score
from features import add_encodings, build_features, encoding_names

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="name of the saved predictions")
p.add_argument("--features", default="full", choices=["basic", "full"])
p.add_argument("--m", type=float, default=20.0, help="smoothing strength of the damage encodings")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--members", type=int, default=3, help="networks per fold")
p.add_argument("--epochs", type=int, default=8)
p.add_argument("--n_folds", type=int, default=N_FOLDS, help="fewer folds for a quick test; nothing is saved")
args = p.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU = DEVICE == "cuda"
WIDTH, DROPOUT, BATCH, LEARNING_RATE, WEIGHT_DECAY = 512, 0.3, 1024, 1e-3, 1e-4
EMBEDDED = CAT + GEO + ["super_code"]
CODES = [f"{c}_code" for c in EMBEDDED]


class MLP(nn.Module):
    def __init__(self, n_numeric, category_sizes):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(s, min(32, 4 + s // 8)) for s in category_sizes)
        self.dropout = nn.Dropout(DROPOUT)
        widths = [n_numeric + sum(e.embedding_dim for e in self.embeddings), WIDTH, WIDTH, WIDTH // 2]
        layers = []
        for n_in, n_out in zip(widths, widths[1:]):
            layers += [nn.Linear(n_in, n_out), nn.BatchNorm1d(n_out), nn.ReLU(), nn.Dropout(DROPOUT)]
        self.layers = nn.Sequential(*layers, nn.Linear(WIDTH // 2, 3))

    def forward(self, numeric, codes):
        embedded = torch.cat([e(codes[:, i]) for i, e in enumerate(self.embeddings)], 1)
        return self.layers(torch.cat([numeric, self.dropout(embedded)], 1))


def to_tensors(X_fit, tables):
    """Scale the numeric columns with quantiles of the training part."""
    scaler = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000,
                                 random_state=0).fit(X_fit[numeric].values)
    return [(torch.tensor(np.nan_to_num(scaler.transform(X[numeric].values).clip(-5, 5)).astype(np.float32), device=DEVICE),
             torch.tensor(X[CODES].values, device=DEVICE)) for X in tables]


@torch.no_grad()
def predict(model, data):
    model.eval()
    return torch.cat([model(data[0][rows], data[1][rows]).float().softmax(1)
                      for rows in torch.arange(len(data[0]), device=DEVICE).split(8192)]).cpu().numpy()


train, y, test = load()
X, X_test = build_features(train, test, args.features)
category_sizes = []
for c, code in zip(EMBEDDED, CODES):    # codes over training and test buildings, so every category is known
    codes, levels = pd.factorize(pd.concat([X[c], X_test[c]], ignore_index=True))
    X[code], X_test[code] = codes[:len(X)], codes[len(X):]
    category_sizes.append(len(levels))
numeric = [c for c in X.columns if c not in EMBEDDED + CODES] + encoding_names("pairs")

oof, test_proba = np.zeros((len(X), 3)), np.zeros((len(X_test), 3))
log = FoldLogger(args.name, len(numeric) + len(EMBEDDED), args.n_folds)
for k, (a, b) in enumerate(folds(y)[:args.n_folds]):
    log.start()
    Xa, (Xb, Xt) = add_encodings(X.iloc[a], y[a], [X.iloc[b], X_test], "pairs", args.m)
    fit, val, unlabeled = to_tensors(Xa, [Xa, Xb, Xt])
    grades, best_epochs = torch.tensor(y[a], device=DEVICE), []
    for member in range(args.members):
        torch.manual_seed(args.seed + 100 * k + member)
        model = MLP(len(numeric), category_sizes).to(DEVICE)
        optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
        steps = len(a) // BATCH
        schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=args.epochs * steps,
                                                       pct_start=0.15)
        scaler = torch.amp.GradScaler(DEVICE, enabled=GPU)
        best_loss, best_state, best_epoch = np.inf, None, 0
        for epoch in range(args.epochs):
            model.train()
            order = torch.randperm(len(a), device=DEVICE)
            for i in range(steps):
                rows = order[i * BATCH:(i + 1) * BATCH]
                with torch.autocast(DEVICE, enabled=GPU):
                    loss = F.cross_entropy(model(fit[0][rows], fit[1][rows]), grades[rows])
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                schedule.step()
            proba = predict(model, val)
            val_loss = -np.log(np.clip(proba[np.arange(len(b)), y[b]], 1e-12, 1)).mean()
            log.tick(member * args.epochs + epoch, val_loss, every=1)
            if val_loss < best_loss:
                best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
        model.load_state_dict(best_state)
        oof[b] += predict(model, val) / args.members
        test_proba += predict(model, unlabeled) / args.members / N_FOLDS
        best_epochs.append(best_epoch + 1)
    log.end(score(y[b], oof[b].argmax(1)), int(np.mean(best_epochs)))

if args.n_folds == N_FOLDS:
    log.finish(score(y, oof.argmax(1)))
    save_model_output(args.name, oof, test_proba, test.building_id)
