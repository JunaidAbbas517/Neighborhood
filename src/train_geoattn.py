"""Train the geo-attention network with five-fold cross-validation.

Each building attends to labeled training buildings of its ward and of its district, weighted by a learned
similarity. A learned gate decides how much to trust the ward, the district or a global prior.

A building never sees its own grade: the context always comes from the training part of the fold, and the
building itself is masked. With --encoding pairs, the damage encodings are given only to the output layer of the
building itself. Context buildings never carry encodings, because those could contain the building's own grade.

Example: python src/train_geoattn.py --name attn_seed0 --seed 0
"""
import argparse
import copy

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import QuantileTransformer

from common import CAT, DISTRICT, GEO, N_FOLDS, REGION, WARD, FoldLogger, folds, load, save_model_output, score
from features import add_encodings, build_features, encoding_names

p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
p.add_argument("--name", required=True, help="name of the saved predictions")
p.add_argument("--features", default="basic", choices=["basic", "full"])
p.add_argument("--encoding", default="none", choices=["none", "pairs"])
p.add_argument("--m", type=float, default=40.0, help="smoothing strength of the damage encodings")
p.add_argument("--seed", type=int, default=0)
p.add_argument("--epochs", type=int, default=6)
p.add_argument("--n_folds", type=int, default=N_FOLDS, help="fewer folds for a quick test; nothing is saved")
args = p.parse_args()

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
GPU = DEVICE == "cuda"
WIDTH, KEY_WIDTH, DROPOUT = 256, 64, 0.1
BATCH, LEARNING_RATE, WEIGHT_DECAY = 1024, 1e-3, 1e-5
K_TRAIN = (32, 64)          # number of ward and district neighbors in training
K_PREDICT = (64, 128)       # and for predictions
DISTRICT_COLUMN = len(CAT) + 1      # position of the district in the table of categories


class Neighbors:
    """Fast sampling of training buildings that lie in the same area."""

    def __init__(self, area, n_areas):
        order = torch.randperm(len(area), device=DEVICE)
        self.rows = order[torch.argsort(area[order], stable=True)]
        self.count = torch.bincount(area, minlength=n_areas)
        self.start = torch.cat([torch.zeros(1, device=DEVICE).long(), self.count.cumsum(0)[:-1]])

    def sample(self, area, k):
        """Return k rows per building and a mask that is False where the area has fewer than k buildings."""
        n = self.count[area].clamp(min=1)
        offset = (torch.rand(len(area), device=DEVICE) * n).long()
        position = (offset[:, None] + torch.arange(k, device=DEVICE)[None]) % n[:, None]
        rows = self.rows[(self.start[area][:, None] + position).clamp(max=len(self.rows) - 1)]
        return rows, torch.arange(k, device=DEVICE)[None] < self.count[area][:, None]


class GeoAttention(nn.Module):
    def __init__(self, n_numeric, category_sizes, n_encodings=0):
        super().__init__()
        self.embeddings = nn.ModuleList(nn.Embedding(s, min(32, 4 + s // 8)) for s in category_sizes)
        n_in = n_numeric + sum(e.embedding_dim for e in self.embeddings)
        self.encoder = nn.Sequential(nn.Linear(n_in, WIDTH), nn.ReLU(), nn.Dropout(DROPOUT),
                                     nn.Linear(WIDTH, WIDTH), nn.ReLU(), nn.Dropout(DROPOUT))
        # One set of attention weights for the ward (0) and one for the district (1).
        self.keys = nn.ModuleList(nn.Linear(WIDTH, KEY_WIDTH) for _ in range(2))
        self.grades = nn.ModuleList(nn.Embedding(3, WIDTH) for _ in range(2))
        self.differences = nn.ModuleList(
            nn.Sequential(nn.Linear(KEY_WIDTH, WIDTH), nn.ReLU(), nn.Linear(WIDTH, WIDTH)) for _ in range(2))
        self.log_scale = nn.Parameter(torch.zeros(2))
        self.prior = nn.Parameter(torch.zeros(WIDTH))
        self.gate = nn.Sequential(nn.Linear(WIDTH + 2, WIDTH // 2), nn.ReLU(), nn.Linear(WIDTH // 2, 3))
        self.encoding_layer = None
        if n_encodings:
            self.encoding_layer = nn.Sequential(nn.Linear(n_encodings, WIDTH // 2), nn.ReLU(), nn.Dropout(DROPOUT))
        self.output = nn.Sequential(nn.Linear(2 * WIDTH + (WIDTH // 2 if n_encodings else 0), WIDTH), nn.ReLU(),
                                    nn.Dropout(DROPOUT), nn.Linear(WIDTH, 2))

    def encode(self, numeric, categories):
        embedded = [e(categories[..., i]) for i, e in enumerate(self.embeddings)]
        return self.encoder(torch.cat([numeric] + embedded, -1))

    def attend(self, level, query, context, grades, mask):
        """Distance attention from each building to its sampled neighbors in one area."""
        difference = self.keys[level](query)[:, None] - self.keys[level](context)
        similarity = -(difference ** 2).sum(-1) * self.log_scale[level].exp()
        any_neighbor = mask.any(1)
        similarity = similarity.masked_fill(~mask, -1e4).masked_fill(~any_neighbor[:, None], 0.0)
        weight = similarity.softmax(1)[..., None]
        value = self.grades[level](grades) + self.differences[level](difference)
        return (weight * value).sum(1) * any_neighbor[:, None].float(), any_neighbor

    def forward(self, numeric, categories, context, rows, masks, counts, encodings=None):
        """Return the log probability of each grade. rows and masks hold the ward and district neighbors."""
        ctx_numeric, ctx_categories, ctx_grades = context
        query = self.encode(numeric, categories)
        both = torch.cat(rows, 1)
        ward, district = self.encode(ctx_numeric[both], ctx_categories[both]).split([r.shape[1] for r in rows], 1)
        r_ward, has_ward = self.attend(0, query, ward, ctx_grades[rows[0]], masks[0])
        r_district, has_district = self.attend(1, query, district, ctx_grades[rows[1]], masks[1])

        # Areas without labeled buildings are masked, so the gate falls back to the district or the prior.
        gate = self.gate(torch.cat([query, counts], -1))
        gate = gate.masked_fill(~torch.stack([has_ward, has_district, torch.ones_like(has_ward)], 1), -1e4).softmax(1)
        summary = gate[:, :1] * r_ward + gate[:, 1:2] * r_district + gate[:, 2:] * self.prior[None]

        parts = [query, summary] + ([self.encoding_layer(encodings)] if self.encoding_layer is not None else [])
        out = self.output(torch.cat(parts, -1))
        # Two ordered decisions: is the damage above grade 1, and if so, is it grade 3?
        above_low, low = F.logsigmoid(out[:, 0]), F.logsigmoid(-out[:, 0])
        return torch.stack([low, above_low + F.logsigmoid(-out[:, 1]), above_low + F.logsigmoid(out[:, 1])], 1)


def to_tensors(X_fit, tables):
    """Scale the numeric columns with quantiles of the training part, and turn categories into codes."""
    encoded = encoding_names(args.encoding)
    numeric = [c for c in X_fit.columns if c not in set(CAT + GEO + ["super_code"] + encoded)]
    scaler = QuantileTransformer(n_quantiles=1000, output_distribution="normal", subsample=100000,
                                 random_state=0).fit(X_fit[numeric].values)
    out = []
    for X in tables:
        values = np.nan_to_num(scaler.transform(X[numeric].values).clip(-5, 5)).astype(np.float32)
        codes = np.column_stack([X[c].cat.codes.values for c in CAT] + [X[REGION].values, X[DISTRICT].values])
        logits = None
        if encoded:
            rate = X[encoded].values.clip(1e-3, 1 - 1e-3)
            logits = torch.tensor((np.log(rate / (1 - rate)) / 3).astype(np.float32), device=DEVICE)
        out.append((torch.tensor(values, device=DEVICE), torch.tensor(codes.astype(np.int64), device=DEVICE),
                    torch.tensor(X[WARD].values, device=DEVICE, dtype=torch.long), logits))
    return out


def run(model, data, rows, context, neighbors, k, training=False):
    """Sample neighbors for these buildings and apply the model."""
    numeric, categories, ward, encodings = data
    w, d = ward[rows], categories[rows, DISTRICT_COLUMN]
    ward_rows, ward_mask = neighbors[0].sample(w, k[0])
    district_rows, district_mask = neighbors[1].sample(d, k[1])
    n_ward, n_district = neighbors[0].count[w].float(), neighbors[1].count[d].float()
    if training:    # the buildings are part of the context themselves: hide their own grades
        ward_mask = ward_mask & (ward_rows != rows[:, None])
        district_mask = district_mask & (district_rows != rows[:, None])
        n_ward, n_district = n_ward - 1, n_district - 1
    counts = torch.stack([n_ward.clamp(min=0).log1p(), n_district.clamp(min=0).log1p()], 1) / 5
    return model(numeric[rows], categories[rows], context, (ward_rows, district_rows), (ward_mask, district_mask),
                 counts, None if encodings is None else encodings[rows])


@torch.no_grad()
def predict(model, data, context, neighbors):
    # The fixed seed makes predictions repeatable. It also resets the random state of the training loop, so the
    # epochs after the first one draw the same batches. This is kept because the reported results were made this way.
    model.eval()
    torch.manual_seed(0)
    out = []
    for rows in torch.arange(len(data[0]), device=DEVICE).split(2048):
        with torch.autocast(DEVICE, enabled=GPU):
            out.append(run(model, data, rows, context, neighbors, K_PREDICT).float().exp())
    return torch.cat(out).cpu().numpy()


def log_loss(y, proba):
    return -np.log(np.clip(proba[np.arange(len(y)), y], 1e-12, 1)).mean()


train, y, test = load()
X, X_test = build_features(train, test, args.features)
n_regions, n_districts, n_wards = (int(max(X[g].max(), X_test[g].max())) + 1 for g in GEO)
category_sizes = [len(X[c].cat.categories) for c in CAT] + [n_regions, n_districts]

oof, test_proba = np.zeros((len(X), 3)), np.zeros((len(X_test), 3))
log = FoldLogger(args.name, X.shape[1] + len(encoding_names(args.encoding)), args.n_folds)
for k, (a, b) in enumerate(folds(y)[:args.n_folds]):
    log.start()
    torch.manual_seed(args.seed + k)
    Xa, (Xb, Xt) = add_encodings(X.iloc[a], y[a], [X.iloc[b], X_test], args.encoding, args.m)
    fit, val, unlabeled = to_tensors(Xa, [Xa, Xb, Xt])
    grades = torch.tensor(y[a], device=DEVICE)
    context = (fit[0], fit[1], grades)
    neighbors = (Neighbors(fit[2], n_wards), Neighbors(fit[1][:, DISTRICT_COLUMN], n_districts))

    model = GeoAttention(fit[0].shape[1], category_sizes, len(encoding_names(args.encoding))).to(DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    steps = len(a) // BATCH
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, LEARNING_RATE, total_steps=args.epochs * steps,
                                                   pct_start=0.1)
    scaler = torch.amp.GradScaler(DEVICE, enabled=GPU)
    best_loss, best_state, best_epoch = np.inf, None, 0
    for epoch in range(args.epochs):
        model.train()
        order = torch.randperm(len(a), device=DEVICE)
        for i in range(steps):
            rows = order[i * BATCH:(i + 1) * BATCH]
            with torch.autocast(DEVICE, enabled=GPU):
                loss = F.nll_loss(run(model, fit, rows, context, neighbors, K_TRAIN, training=True), grades[rows])
            optimizer.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scaler.update()
            schedule.step()
        val_loss = log_loss(y[b], predict(model, val, context, neighbors))
        log.tick(epoch, val_loss, every=1)
        if val_loss < best_loss:
            best_loss, best_epoch, best_state = val_loss, epoch, copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    oof[b] = predict(model, val, context, neighbors)
    test_proba += predict(model, unlabeled, context, neighbors) / N_FOLDS
    log.end(score(y[b], oof[b].argmax(1)), best_epoch + 1)

if args.n_folds == N_FOLDS:
    log.finish(score(y, oof.argmax(1)))
    save_model_output(args.name, oof, test_proba, test.building_id)
