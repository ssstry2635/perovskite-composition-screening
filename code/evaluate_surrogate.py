"""Evaluate grouped generalization, the low-V tail, and blind ranking stability.

"""
import argparse
import time

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.model_selection import GroupKFold
from threadpoolctl import threadpool_limits

from data_utils import CompositionFeatures, RESULTS, SEED, load, save_json
from train_surrogate import fit_model, metrics, predict

OUT = RESULTS / "problem1/robustness"
METHODS = ["published_ensemble", "property_plug_in", "component_expectation"]


def penalty_components(frame):
    deviations = np.column_stack([frame.e_form - .21, 1.4 - frame.gap, frame.gap - 3.1,
                                  5.73 - frame.vbm, frame.cbm - 4.5])
    return np.square(np.maximum(deviations, 0) / .5)


def fit_components(train, features):
    x = features.transform(train)
    components = penalty_components(train)
    models = []
    for column in components.T:
        model = HistGradientBoostingRegressor(loss="poisson", max_iter=300, max_leaf_nodes=23,
                                              learning_rate=.06, l2_regularization=2., min_samples_leaf=15,
                                              early_stopping=False, categorical_features=[0, 1, 2],
                                              random_state=SEED)
        models.append(model.fit(x, column) if np.any(column > 0) else None)
    return models


def predict_components(models, frame, features):
    x = features.transform(frame)
    return sum(model.predict(x) for model in models if model is not None)


def fit_alternatives(train, features):
    return {
        "published_ensemble": {"ensemble": [fit_model(name, train, features)
                                            for name in ["extra_log", "hgb_weighted"]]},
        "property_plug_in": fit_model("physics_hgb", train, features),
        "component_expectation": fit_components(train, features),
    }


def evaluate(models, frame, features):
    return {name: predict_components(model, frame, features) if name == "component_expectation"
            else predict(model, frame, features) for name, model in models.items()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--summarize-existing", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train, validation, hidden = [load(name) for name in ["02_castelli_train.csv", "03_castelli_val.csv",
                                                        "04_castelli_test_holdout.csv"]]
    if args.summarize_existing:
        summarize(train, validation, hidden)
        return
    features = CompositionFeatures(set(train.A) | set(train.B))
    pair = train.A + ":" + train.B
    oof = train[["id", "A", "B", "X", "V"]].copy()
    oof["fold"] = 0
    fold_metrics, blind_members = [], []
    rows = []
    with threadpool_limits(limits=4):
        splitter = GroupKFold(n_splits=4, shuffle=True, random_state=SEED)
        for fold, (fit, test) in enumerate(splitter.split(train, groups=pair), 1):
            started = time.perf_counter()
            if set(pair.iloc[fit]) & set(pair.iloc[test]):
                raise ValueError("Group overlap")
            models = fit_alternatives(train.iloc[fit], features)
            predictions = evaluate(models, train.iloc[test], features)
            oof.loc[test, "fold"] = fold
            for name, values in predictions.items():
                oof.loc[test, name] = values
                fold_metrics.append({"fold": fold, "model": name, **metrics(train.V.iloc[test].to_numpy(), values)})
            blind_members.append(predict(models["published_ensemble"], hidden, features))
            print({"fold": fold, "seconds": round(time.perf_counter() - started, 1)}, flush=True)
        if (oof[METHODS].isna().any().any() or not oof.fold.between(1, 4).all()
                or not oof.groupby(["A", "B"]).fold.nunique().eq(1).all()):
            raise ValueError("Incomplete cross-fitted coverage")
        for name in METHODS:
            rows.append({"protocol": "grouped cross-fit", "model": name, **metrics(oof.V, oof[name])})
        saved_validation = pd.read_csv(RESULTS / "problem1/validation_predictions.csv")
        if not np.array_equal(saved_validation.id, validation.id):
            raise ValueError("Previously saved predictions do not align")
        component = fit_components(train, features)
        comparison = {"published_ensemble": saved_validation.blend.to_numpy(),
                      "property_plug_in": saved_validation.physics_hgb.to_numpy(),
                      "component_expectation": predict_components(component, validation, features)}
        for name, values in comparison.items():
            rows.append({"protocol": "held-out validation", "model": name, **metrics(validation.V, values)})
        truncated = train[train.V.ge(1)]
        stress = fit_alternatives(truncated, features)
        stress_predictions = evaluate(stress, validation, features)
        for name, values in stress_predictions.items():
            rows.append({"protocol": "tail stress on validation", "model": name, **metrics(validation.V, values)})
    oof.to_csv(OUT / "grouped_oof.csv", index=False)
    pd.DataFrame(fold_metrics).to_csv(OUT / "fold_metrics.csv", index=False)
    comparisons = validation[["id", "V"]].assign(**comparison)
    comparisons.assign(**{f"tail_stress_{name}": values for name, values in stress_predictions.items()}).to_csv(
        OUT / "validation_predictions.csv", index=False)
    pd.DataFrame(rows).to_csv(OUT / "generalization.csv", index=False)

    members = np.asarray(blind_members)
    official = pd.read_csv(RESULTS / "problem1/holdout_predictions_train_only.csv")
    if not np.array_equal(official.id, hidden.id):
        raise ValueError("Blind predictions do not align")
    ranks = np.argsort(np.argsort(members, axis=1, kind="stable"), axis=1, kind="stable") + 1
    hidden[["id", "formula", "A", "B", "X"]].assign(
        published_V=official.V_pred, median_V=np.median(members, axis=0),
        min_rank=ranks.min(axis=0), max_rank=ranks.max(axis=0), top50_occurrences=(ranks <= 50).sum(axis=0)
    ).to_csv(OUT / "blind_rank_stability.csv", index=False)
    summarize(train, validation, hidden)


def summarize(train, validation, hidden):
    oof = pd.read_csv(OUT / "grouped_oof.csv")
    blind = pd.read_csv(OUT / "blind_rank_stability.csv")
    comparison = pd.read_csv(OUT / "validation_predictions.csv")
    if (not np.array_equal(blind.id, hidden.id) or not np.array_equal(oof.id, train.id)
            or not np.array_equal(comparison.id, validation.id)
            or not oof.groupby(["A", "B"]).fold.nunique().eq(1).all()
            or blind.top50_occurrences.sum() != 200):
        raise ValueError("Stored audit rows do not align with the official split")
    blind_top = blind.nsmallest(50, "published_V")
    mean_shared = float(blind_top.top50_occurrences.sum() / 4)
    generalization = pd.read_csv(OUT / "generalization.csv")
    summary = {"folds": 4, "crossfit_rows": len(oof), "near_target_training_rows_removed": int(train.V.lt(1).sum()),
               "near_target_validation_rows": int(validation.V.lt(1).sum()),
               "blind_top50_mean_shared_vs_full_training_fit": mean_shared,
               "model_metrics": generalization.to_dict("records"),
               "validation_protocol": "grouped cross-fitting"}
    save_json(OUT / "summary.json", summary)
    print(generalization[["protocol", "model", "rmse", "selection_score", "top50_hits_V_lt_1"]].to_string(index=False), flush=True)


if __name__ == "__main__":
    main()
