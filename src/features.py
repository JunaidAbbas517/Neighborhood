"""Features.

Label-free features describe a building and its neighborhood. They use the attributes of the training
and test buildings, but never a damage grade.

Damage encodings are smoothed damage rates of the region, district and ward of a building. They use damage
grades, so they are always computed out of fold: no building sees its own grade.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold

from common import CAT, DISTRICT, GEO, REGION, WARD

MATERIALS = [f"has_superstructure_{m}" for m in (
    "adobe_mud", "mud_mortar_stone", "stone_flag", "cement_mortar_stone", "mud_mortar_brick",
    "cement_mortar_brick", "timber", "bamboo", "rc_non_engineered", "rc_engineered", "other")]
WEAK = [f"has_superstructure_{m}" for m in ("adobe_mud", "mud_mortar_stone", "stone_flag", "mud_mortar_brick")]
STRONG = [f"has_superstructure_{m}" for m in (
    "cement_mortar_stone", "cement_mortar_brick", "rc_non_engineered", "rc_engineered")]
SIZES = ["age", "area_percentage", "height_percentage", "count_floors_pre_eq"]


# ---------------------------------------------------------------- label-free features

def raw_features(df):
    """The 38 original attributes."""
    X = df.drop(columns="building_id").copy()
    for c in CAT:
        X[c] = X[c].astype("category")
    return X


def basic_features(df):
    """Building descriptors and the average building of each ward and district."""
    X = raw_features(df)
    X["age_unknown"] = (X.age >= 200).astype(int)       # recorded ages of 200 and 995 are codes, not ages
    X["age"] = X.age.where(X.age < 200)

    X["height_per_floor"] = X.height_percentage / X.count_floors_pre_eq
    X["height_area_ratio"] = X.height_percentage / X.area_percentage
    X["volume"] = X.height_percentage * X.area_percentage
    X["n_materials"] = X[MATERIALS].sum(axis=1)
    X["weak_masonry"] = X[WEAK].max(axis=1)
    X["strong_frame"] = X[STRONG].max(axis=1)
    X["weak_only"] = X.weak_masonry * (1 - X.strong_frame)
    X["n_secondary"] = X.filter(like="has_secondary_use_").sum(axis=1)
    # One code for the combination of wall materials, so that a single split can isolate a combination.
    X["super_code"] = (X[MATERIALS].values * (1 << np.arange(len(MATERIALS)))).sum(axis=1)
    # Construction types that often have low damage.
    X["is_found_i"] = (df.foundation_type == "i").astype(int).values
    X["is_roof_x"] = (df.roof_type == "x").astype(int).values
    X["is_ground_v"] = (df.ground_floor_type == "v").astype(int).values

    averaged = SIZES + ["weak_masonry", "strong_frame", "has_superstructure_timber",
                        "has_superstructure_mud_mortar_stone", "is_found_i", "is_roof_x", "is_ground_v"]
    for g in GEO:
        X[f"{g}_count"] = X.groupby(g)[g].transform("size")
    for g in (DISTRICT, WARD):
        area = X.groupby(g)
        for c in averaged:
            X[f"{g}_mean_{c}"] = area[c].transform("mean")
        X[f"{g}_rel_age"] = X.age - X[f"{g}_mean_age"]
        X[f"{g}_rel_height"] = X.height_percentage - X[f"{g}_mean_height_percentage"]
        X[f"{g}_rel_area"] = X.area_percentage - X[f"{g}_mean_area_percentage"]
    X["super_code_geo3_count"] = X.groupby([WARD, "super_code"]).age.transform("size")
    return X


def neighborhood_profile(X):
    """Add the detailed profile of each ward and district to basic_features: the share of every category,
    the spread of sizes, the rank of a building in its area, and how common its own type is there."""
    new = {}
    flags = MATERIALS + ["has_secondary_use", "weak_only"]
    for g in (DISTRICT, WARD):
        area, n = X.groupby(g), X[f"{g}_count"]
        for c in flags + ["count_families", "n_materials", "n_secondary"]:
            if f"{g}_mean_{c}" not in X:
                new[f"{g}_mean_{c}"] = area[c].transform("mean")
        for c in SIZES:
            new[f"{g}_std_{c}"] = area[c].transform("std")
            new[f"{g}_pct_{c}"] = area[c].rank(pct=True)
        new[f"{g}_nunique_super"] = area["super_code"].transform("nunique")
        for c in CAT:
            codes = X[c].cat.codes
            for i, level in enumerate(X[c].cat.categories):
                new[f"{g}_share_{c}_{level}"] = (codes == i).groupby(X[g]).transform("mean")
            new[f"{g}_own_share_{c}"] = X.groupby([g, c], observed=True)[g].transform("size") / n
        new[f"{g}_own_share_super"] = X.groupby([g, "super_code"])[g].transform("size") / n
        new[f"{g}_own_share_floors"] = X.groupby([g, "count_floors_pre_eq"])[g].transform("size") / n
        twin = pd.util.hash_pandas_object(X[[g] + TWIN_COLUMNS], index=False)
        new[f"{g}_twin_count"] = twin.groupby(twin.values).transform("size").values
    for c in flags + SIZES + ["is_found_i", "is_roof_x", "is_ground_v"]:
        new[f"{REGION}_mean_{c}"] = X.groupby(REGION)[c].transform("mean")
    new["ward_share_of_district"] = X[f"{WARD}_count"] / X[f"{DISTRICT}_count"]
    new["district_share_of_region"] = X[f"{DISTRICT}_count"] / X[f"{REGION}_count"]
    new["wards_in_district"] = X.groupby(DISTRICT)[WARD].transform("nunique")
    return pd.concat([X, pd.DataFrame(new, index=X.index).astype(np.float32)], axis=1)


def build_features(train, test, kind="full"):
    """Return the label-free features of the training and test buildings.

    raw: the original attributes; basic: plus descriptors and local averages; full: plus the neighborhood profile.
    """
    both = pd.concat([train, test], ignore_index=True)
    X = raw_features(both) if kind == "raw" else basic_features(both)
    if kind == "full":
        X = neighborhood_profile(X)
    return X.iloc[:len(train)].reset_index(drop=True), X.iloc[len(train):].reset_index(drop=True)


# ---------------------------------------------------------------- damage encodings

# A building is a twin of another one if these attributes are all the same.
TWIN_COLUMNS = ["count_floors_pre_eq", "age", "area_percentage", "height_percentage", "count_families",
                "has_secondary_use", "n_secondary", "super_code"] + CAT
# How each construction type fared in each area.
PAIRS = [(DISTRICT, "foundation_type"), (WARD, "foundation_type"), (DISTRICT, "roof_type"),
         (DISTRICT, "ground_floor_type"), (DISTRICT, "other_floor_type"), (DISTRICT, "super_code"),
         (WARD, "super_code"), (DISTRICT, "count_floors_pre_eq")]
# More pairs with much smaller groups, used by one model of the ensemble. They get a lighter smoothing.
FINE_PAIRS = [(WARD, "roof_type"), (WARD, "ground_floor_type"), (WARD, "other_floor_type"),
              (WARD, "count_floors_pre_eq"), (WARD, "position"), (WARD, "age"), (DISTRICT, "age"),
              (WARD, "twin"), (DISTRICT, "twin")]
M_FINE = 3.0
# area: 6 encodings (2 damage rates x 3 area levels); pairs: 22 encodings; fine: 40 encodings.
ENCODINGS = {"area": [], "pairs": PAIRS, "fine": PAIRS + FINE_PAIRS}
SHORT = {REGION: "l1", DISTRICT: "l2", WARD: "l3"}


def encoding_names(kind):
    if kind == "none":
        return []
    rates = ("ge2", "eq3")      # P(grade >= 2) and P(grade = 3)
    return ([f"te_{r}_{SHORT[g]}" for r in rates for g in GEO]
            + [f"te_{r}_{SHORT[g]}_x_{c}" for r in rates for g, c in ENCODINGS[kind]])


def _keys(X, g, c=None):
    if c is None:
        return X[g].values.astype(np.int64)
    if c == "twin":
        return pd.util.hash_pandas_object(X[[g] + TWIN_COLUMNS], index=False).values
    return (X[g].astype(str) + "_" + X[c].astype(str)).values


def _smoothed_rate(keys_fit, target, keys_apply, parent_rate, m):
    """Rate of each group, moved toward the rate of its parent as if m more buildings had the parent's rate."""
    groups = pd.DataFrame({"key": keys_fit, "target": target}).groupby("key").target.agg(["sum", "count"])
    total = pd.Series(keys_apply).map(groups["sum"]).fillna(0).values
    n = pd.Series(keys_apply).map(groups["count"]).fillna(0).values
    return (total + m * parent_rate) / (n + m)


def encode(X_fit, y_fit, X_apply, kind="pairs", m=40.0):
    """Damage rates computed from X_fit, for the buildings in X_apply. Each ward is smoothed toward its
    district, each district toward its region, and each area-structure pair toward its area."""
    area_rates, pair_rates = [], []
    for target in ((y_fit >= 1).astype(float), (y_fit == 2).astype(float)):
        rate, by_level = np.full(len(X_apply), target.mean()), {}
        for g in GEO:
            rate = by_level[g] = _smoothed_rate(_keys(X_fit, g), target, _keys(X_apply, g), rate, m)
            area_rates.append(rate)
        for g, c in ENCODINGS[kind]:
            strength = M_FINE if (g, c) in FINE_PAIRS else m
            pair_rates.append(_smoothed_rate(_keys(X_fit, g, c), target, _keys(X_apply, g, c), by_level[g], strength))
    return pd.DataFrame(np.column_stack(area_rates + pair_rates), columns=encoding_names(kind), index=X_apply.index)


def add_encodings(X_fit, y_fit, others, kind="pairs", m=40.0, n_splits=5):
    """Add damage encodings to the training rows and to every table in `others`.

    Training rows are encoded with an inner split, each part from the other parts. All other buildings are
    encoded from the complete training part.
    """
    if kind == "none":
        return X_fit, others
    inner = pd.DataFrame(index=X_fit.index, columns=encoding_names(kind), dtype=float)
    for a, b in StratifiedKFold(n_splits, shuffle=True, random_state=0).split(X_fit, y_fit):
        inner.iloc[b] = encode(X_fit.iloc[a], y_fit[a], X_fit.iloc[b], kind, m).values
    return (pd.concat([X_fit, inner], axis=1),
            [pd.concat([X, encode(X_fit, y_fit, X, kind, m)], axis=1) for X in others])
