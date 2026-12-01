"""Compare composition surrogates on the official split and predict blind compositions.

No hidden physical labels are read or retrieved.
"""
import argparse
import time
import joblib
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.ensemble import ExtraTreesRegressor, HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import average_precision_score, mean_absolute_error, mean_squared_error, ndcg_score, r2_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from data_utils import CompositionFeatures, RESULTS, SEED, load, save_json, violation

OUT = RESULTS / "problem1"
PHYSICS = ["e_form", "gap", "vbm", "cbm"]


def metrics(y, predicted):
    y = np.asarray(y)
    predicted = np.asarray(predicted)
    result = {"rmse": float(np.sqrt(mean_squared_error(y, predicted))),
              "mae": float(mean_absolute_error(y, predicted)), "r2": float(r2_score(y, predicted)),
              "log_rmse": float(np.sqrt(mean_squared_error(np.log1p(y), np.log1p(predicted)))),
              "spearman": float(spearmanr(y, predicted).statistic)}
    relevance = np.exp(-y / 2)
    for k in [20, 50, 100]:
        chosen = np.argsort(predicted, kind="stable")[:k]
        result[f"ndcg{k}"] = float(ndcg_score(relevance[None, :], -predicted[None, :], k=k))
        result[f"top{k}_mean_true_V"] = float(np.mean(y[chosen]))
        result[f"top{k}_hits_V_lt_1"] = int(np.sum(y[chosen] < 1))
        result[f"top{k}_hits_V_lt_2"] = int(np.sum(y[chosen] < 2))
    for threshold in [1, 2]:
        positives = y < threshold
        result[f"AP_V_lt_{threshold}"] = float(average_precision_score(positives, -predicted)) if np.any(positives) else np.nan
    result["selection_score"] = (result["ndcg50"] + result["ndcg100"]) / 2
    return result


def estimator(name):
    if name == "ridge_log":
        return make_pipeline(StandardScaler(), Ridge(alpha=30))
    if name.startswith("extra"):
        return ExtraTreesRegressor(n_estimators=350, min_samples_leaf=1 if name == "extra_log" else 3,
                                   max_features=.9, random_state=SEED, n_jobs=4)
    return HistGradientBoostingRegressor(
        max_iter=350, max_leaf_nodes=15 if name == "hgb_log" else 31,
        learning_rate=.06, l2_regularization=2., min_samples_leaf=15,
        early_stopping=False, categorical_features=[0, 1, 2], random_state=SEED,
    )


def fit_model(name, frame, features):
    kind = "onehot" if name.startswith(("ridge", "extra")) else "numeric"
    x = features.transform(frame, kind)
    weights = 1 + 4 * np.exp(-frame.V.to_numpy() / 5)
    if name == "physics_hgb":
        models = []
        for column in PHYSICS:
            y = np.log1p(frame[column]) if column == "gap" else frame[column]
            models.append(estimator(name).fit(x, y, sample_weight=weights))
        return {"models": models, "kind": kind, "physics": True}
    model = estimator(name)
    y = np.log1p(frame.V.to_numpy())
    if name == "hgb_weighted":
        model.fit(x, y, sample_weight=weights)
    else:
        model.fit(x, y)
    return {"models": [model], "kind": kind, "physics": False}


def predict(model, frame, features):
    if "ensemble" in model:
        parts = [predict(part, frame, features) for part in model["ensemble"]]
        return np.expm1(np.mean(np.log1p(parts), axis=0)).clip(0)
    x = features.transform(frame, model["kind"])
    if model["physics"]:
        p = np.column_stack([member.predict(x) for member in model["models"]])
        p[:, 1] = np.expm1(np.clip(p[:, 1], -10, 10)).clip(0)
        return violation(p)
    return np.expm1(np.clip(model["models"][0].predict(x), -10, 10)).clip(0)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit-only", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, test = [load(f) for f in ["02_castelli_train.csv", "03_castelli_val.csv", "04_castelli_test_holdout.csv"]]
    features = CompositionFeatures(set(train.A) | set(train.B))
    features.save(OUT / "feature_specification.json")
    names = ["ridge_log", "extra_log", "extra_smooth", "hgb_log", "hgb_weighted", "physics_hgb"]
    configs = {"seed": SEED, "threads": 4, "candidate_models": names,
               "selection_rule": "maximum mean NDCG@50 and NDCG@100, relevance exp(-V/2)",
               "training_file": "02_castelli_train.csv",
               "selection_file": "03_castelli_val.csv",
               "prediction_file": "04_castelli_test_holdout.csv"}
    save_json(OUT / "experiment_configuration.json", configs)
    timings, rows, predictions = {}, [], {}
    models = {}
    with threadpool_limits(limits=4):
        if not args.refit_only:
            for name in names:
                start = time.perf_counter()
                fitted = fit_model(name, train, features)
                predicted = predict(fitted, val, features)
                timings[name] = time.perf_counter() - start
                row = {"model": name, **metrics(val.V.to_numpy(), predicted), "fit_predict_seconds": timings[name]}
                rows.append(row); predictions[name] = predicted; models[name] = fitted
                pd.DataFrame(rows).to_csv(OUT / "model_comparison.csv", index=False)
                print({"model": name, "selection_score": round(row["selection_score"], 4),
                       "rmse": round(row["rmse"], 4), "hits_V_lt_1_at_50": row["top50_hits_V_lt_1"],
                       "seconds": round(timings[name], 2)}, flush=True)
            ensemble_names = ["extra_log", "hgb_weighted"]
            blended = {"ensemble": [models[name] for name in ensemble_names]}
            predicted = predict(blended, val, features)
            rows.append({"model": "blend", **metrics(val.V.to_numpy(), predicted),
                         "fit_predict_seconds": sum(timings[name] for name in ensemble_names)})
            models["blend"] = blended; predictions["blend"] = predicted
            comparison = pd.DataFrame(rows).sort_values(["selection_score", "rmse"], ascending=[False, True])
            comparison.to_csv(OUT / "model_comparison.csv", index=False)
            selected = comparison.iloc[0]["model"]
            validation = val[["id", "formula", "A", "B", "X", "V"]].copy()
            for name, predicted in predictions.items(): validation[name] = predicted
            validation.to_csv(OUT / "validation_predictions.csv", index=False)
            model = models[selected]
            joblib.dump({"model": model, "features": features}, OUT / "selected_train_only.joblib")
            holdout = test.copy()
            holdout["V_pred"] = predict(model, test, features)
            holdout.to_csv(OUT / "holdout_predictions_train_only.csv", index=False)
            subgroups = [{"X": group, **metrics(part.V.to_numpy(), predictions[selected][part.index])}
                         for group, part in val.groupby("X")]
            pd.DataFrame(subgroups).to_csv(OUT / "selected_by_X.csv", index=False)
            save_json(OUT / "selection.json", {"selected_model": selected,
                      "metrics": comparison.iloc[0].to_dict(),
                      "training_file": "02_castelli_train.csv",
                      "selection_file": "03_castelli_val.csv",
                      "prediction_file": "04_castelli_test_holdout.csv"})
        else:
            import json
            selected = json.loads((OUT / "selection.json").read_text(encoding="utf-8"))["selected_model"]
        all_known = pd.concat([train, val], ignore_index=True)
        start = time.perf_counter()
        if selected == "blend":
            final = {"ensemble": [fit_model(n, all_known, features) for n in ["extra_log", "hgb_weighted"]]}
        else:
            final = fit_model(selected, all_known, features)
        joblib.dump({"model": final, "features": features}, OUT / "selected_refit_02_03.joblib")
        # Evaluate the complete composition taxonomy with the fitted model.
        import itertools
        grid = pd.DataFrame(itertools.product(features.elements, features.elements, ["O3", "NO2", "FO2"]), columns=["A", "B", "X"])
        pstart = time.perf_counter()
        grid["V_pred"] = predict(final, grid, features)
        prediction_seconds = time.perf_counter() - pstart
        identity = pd.concat([train, val, test], ignore_index=True)[["id", "formula", "A", "B", "X"]]
        grid = grid.merge(identity, on=["A", "B", "X"], how="left", validate="one_to_one")
        if grid.id.isna().any() or not np.isfinite(grid.V_pred).all():
            raise ValueError("Candidate prediction alignment failed")
        grid["known_label_available"] = grid.id.isin(set(all_known.id))
        grid.to_csv(OUT / "q2_q3_grid_predictions.csv", index=False)
        save_json(OUT / "refit_timing.json", {"selected_model": selected,
                  "refit_and_grid_total_seconds": time.perf_counter() - start,
                  "grid_prediction_seconds": prediction_seconds,
                  "predicted_candidates": len(grid)})
    print({"selected_model": selected, "holdout_rows": len(test), "optimization_grid_rows": len(grid)}, flush=True)


if __name__ == "__main__":
    main()
