"""Select a nonnegative log-scale consensus using saved group-held-out predictions."""

import hashlib
import itertools
import json

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_utils import RESULTS, load, save_json
from train_surrogate import fit_model, metrics, predict
from evaluate_surrogate import fit_components, predict_components
from optimization_utils import paired_group_checks

OUT = RESULTS / "problem1/fusion"
GRID = (0., .15, .30, .45, .50)
HEADS = ["published_ensemble", "property_plug_in", "component_expectation"]
POOL_NAMES = ["02_castelli_train.csv", "03_castelli_val.csv", "04_castelli_test_holdout.csv"]


def fuse(heads, weights):
    return np.expm1(np.log1p(np.maximum(heads, 0.)) @ weights)


def choose_weights(oof):
    items = []
    for alpha, beta in itertools.product(GRID, repeat=2):
        if alpha+beta > .75+1e-12:
            continue
        w = np.array([1-alpha-beta, alpha, beta])
        for fold, group in oof.groupby("fold"):
            result = metrics(group.V, fuse(group[HEADS].to_numpy(), w))
            items.append(dict(alpha=alpha, beta=beta, fold=int(fold), **result))
    rows = pd.DataFrame(items)
    mean = rows.groupby(["alpha", "beta"], as_index=False)[["selection_score", "rmse", "top50_hits_V_lt_1"]].mean()
    best = mean.sort_values(["selection_score", "rmse", "alpha", "beta"], ascending=[False, True, True, True]).iloc[0]
    return rows, mean, np.array([1-best.alpha-best.beta, best.alpha, best.beta])


def bundle_from(train, model_file, weights):
    stored = joblib.load(model_file)
    features = stored["features"]
    plugin = fit_model("physics_hgb", train, features)
    components = fit_components(train, features)
    return {"base": stored["model"], "plugin": plugin, "components": components, "features": features, "weights": weights}


def score_bundle(bundle, candidates):
    f = bundle["features"]
    scores = np.column_stack([predict(bundle["base"], candidates, f), predict(bundle["plugin"], candidates, f),
                              predict_components(bundle["components"], candidates, f)])
    return fuse(scores, bundle["weights"]), scores


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    train, val, blind = [load(name) for name in POOL_NAMES]
    parts = [{tuple(x) for x in g[["A", "B"]].to_numpy()} for g in (train, val, blind)]
    if any(parts[i] & parts[j] for i, j in itertools.combinations(range(3), 2)):
        raise ValueError("Official split has overlapping A/B groups")
    old = RESULTS / "problem1/robustness"
    oof = pd.read_csv(old/"grouped_oof.csv")
    if (not oof.groupby(["A", "B"]).fold.nunique().eq(1).all() or
            not train[["id", "A", "B", "X", "V"]].equals(oof[["id", "A", "B", "X", "V"]])):
        raise ValueError("Invalid OOF prediction alignment")
    source = RESULTS/"problem1"
    with threadpool_limits(limits=4):
        rows, aggregate, weights = choose_weights(oof)
        bundle_02 = bundle_from(train, source/"selected_train_only.joblib", weights)
        validation, heads = score_bundle(bundle_02, val)
        prior = pd.read_csv(old/"validation_predictions.csv").set_index("id").loc[val.id]
        if not np.allclose(prior[HEADS].to_numpy(), heads, rtol=0, atol=1e-10):
            raise ValueError("Refit does not reproduce the validation heads used to check the method")
        before = metrics(val.V, heads[:, 0]); after = metrics(val.V, validation)
        if not (after["selection_score"] > before["selection_score"]+.005 and after["rmse"] < before["rmse"]
                and after["top50_hits_V_lt_1"] >= before["top50_hits_V_lt_1"]):
            raise ValueError("Frozen consensus fails promotion on selection-validation metrics")
        validation_frame = val[["id", "A", "B", "X", "V"]].assign(before=heads[:,0], V_pred=validation)
        prediction, _ = score_bundle(bundle_02, blind)
        bundle_0203 = bundle_from(pd.concat([train, val], ignore_index=True), source/"selected_refit_02_03.joblib", weights)
        np.testing.assert_allclose(fuse(heads, weights), validation, rtol=0, atol=1e-10)
    joblib.dump(bundle_02, OUT/"fusion_02.joblib")
    joblib.dump(bundle_0203, OUT/"fusion_0203.joblib")
    rows.to_csv(OUT/"fold_metrics.csv", index=False)
    aggregate.to_csv(OUT/"weight_trials.csv", index=False)
    validation_frame.to_csv(OUT/"validation.csv", index=False)
    blind.assign(V_pred=prediction).to_csv(OUT/"holdout_predictions.csv", index=False)
    summary = {"weights": weights.tolist(), "validation_before": before, "validation_after": after,
               "validation_pair_bootstrap": paired_group_checks(validation_frame, OUT),
               "prediction_rows": len(blind),
               "train_id_sha256": hashlib.sha256(train.id.to_numpy(np.int64).tobytes()).hexdigest(),
               "train_row_counts": [len(train), len(train)+len(val)],
               "method": "weights selected by grouped cross-validation on 02_castelli_train.csv"}
    save_json(OUT/"summary.json", summary)
    print({"weights": weights.tolist(), "validation_ndcg": after["selection_score"],
           "validation_rmse": after["rmse"], "validation_hits50": after["top50_hits_V_lt_1"],
           "bootstrap": summary["validation_pair_bootstrap"]}, flush=True)


if __name__ == "__main__":
    main()
