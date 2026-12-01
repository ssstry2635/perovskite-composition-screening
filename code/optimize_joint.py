"""Refit the promoted chemistry consensus and certify both nested questions."""

import hashlib
import json
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_utils import RESULTS, SEED, load, save_json
from train_surrogate import metrics, predict
from fit_chemistry_surrogate import (
    OUT as CHEM,
    ChemistryFeatures,
    combine,
    fit_ensemble,
)
from optimization_utils import (
    POOLS,
    TOL,
    Stream,
    build_joint,
    run_solver,
    check_joint_results,
    paired_group_checks,
)

OUT = RESULTS / "optimization/chemistry_joint"


def get_state(bundle, n):
    result = []
    for name in ("chem", "original"):
        model = bundle[name]["model"]["ensemble"][0]["models"][0]
        trees = model.estimators_
        stm = Stream(
            [lambda x, t=t: t.predict(x, check_input=False) for t in trees],
            [t.tree_.value[t.tree_.children_left < 0, 0, 0] for t in trees],
            0.,
            1 / len(trees),
            False,
        )
        result.append(stm.state(n))
    return result


def screen(pool, bundle):
    n = len(pool)
    weight = bundle["weight"]
    ordered = [bundle[name] for name in ("chem", "original")]
    features = [item["features"] for item in ordered]
    boost = [item["model"]["ensemble"][1]["models"][0] for item in ordered]
    h = np.zeros((2, n))
    depth = np.zeros((2, n), dtype=int)
    forests = get_state(bundle, n)
    exact = np.zeros(n, dtype=bool)
    trace = []
    all_rows = np.arange(n)
    h_matrices = [f.transform(pool) for f in features]
    f_mats = [None, None]

    def eval_hgb(k, rows):
        if len(rows):
            h[k, rows] = np.clip(
                boost[k].predict(h_matrices[k][rows]), 0., 10.
            )
            depth[k, rows] = boost[k].n_iter_

    def eval_et(k, rows, stop):
        if not len(rows):
            return
        if f_mats[k] is None:
            f_mats[k] = features[k].transform(pool, "onehot").astype(np.float32)
        forests[k].advance(rows, stop, f_mats[k][rows])

    def bound():
        return .5 * (
            weight * (h[0] + forests[0].bound())
            + (1 - weight) * (h[1] + forests[1].bound())
        )

    eval_hgb(0, all_rows)
    seed = np.argsort(bound(), kind="stable")[:8]
    eval_hgb(1, seed)
    for k in (0, 1):
        eval_et(k, seed, 350)
    exact[seed] = True
    upper = np.partition(bound()[seed], 1)[1]
    active = ~exact
    for name, model, stop in [
        ("original_HGB", -1, 350),
        *(("chem_ET", 0, t) for t in (32, 96, 192, 350)),
        *(("original_ET", 1, t) for t in (32, 96, 192, 350)),
    ]:
        active &= bound() <= upper + TOL
        todo = np.flatnonzero(active)
        trace.append(
            dict(
                stage=name,
                target_depth=stop,
                rows=len(todo),
                upper_log=float(upper),
            )
        )
        if model < 0:
            eval_hgb(1, todo)
        else:
            eval_et(model, todo, stop)
    exact |= active
    cert = pool[["id", "A", "B", "X", "formula"]].assign(
        lower_V=np.expm1(bound()),
        exact=exact,
        chem_hgb_depth=depth[0],
        old_hgb_depth=depth[1],
        chem_et_depth=forests[0].depth,
        old_et_depth=forests[1].depth,
    )
    counters = [c for c in cert.columns if c.endswith("_depth")]
    if (
        not cert.loc[exact, counters].eq(350).all().all()
        or cert.lower_V[~exact].le(np.expm1(upper)).any()
    ):
        raise ValueError("Invalid exact/screened partition")
    return cert, trace, int(cert[counters].to_numpy().sum())


def score(bundle, frame):
    both = [
        predict(bundle[k]["model"], frame, bundle[k]["features"])
        for k in ("original", "chem")
    ]
    return combine(*both, bundle["weight"])


def solve_pool(kind, bundle):
    q2, q3 = [
        load(POOLS[(q, kind)]).sort_values(
            ["A", "B", "X"], ignore_index=True
        )
        for q in (2, 3)
    ]
    if set(q2.id) != set(q3.loc[q3.X.eq("NO2"), "id"]):
        raise ValueError("Q2 does not equal the official NO2 subdomain")
    extra = q3[~q3.id.isin(q2.id)].reset_index(drop=True)
    begin = time.perf_counter()
    a, b = [screen(frame, bundle) for frame in (q2, extra)]
    left = (
        a[0][a[0].exact]
        .sort_values(["lower_V", "id"])
        .head(32)
        .reset_index(drop=True)
    )
    right = pd.concat(
        [left, b[0][b[0].exact].sort_values(["lower_V", "id"]).head(32)],
        ignore_index=True,
    )
    coeff = [np.log1p(frame.lower_V.to_numpy()) for frame in (left, right)]
    matrix, loc = build_joint(coeff)
    prep = time.perf_counter() - begin
    record = []
    for seed in range(SEED, SEED + 3):
        begin = time.perf_counter()
        selected, spins, feasible = run_solver(matrix, loc, coeff, seed)
        end = time.perf_counter() - begin
        c, d = [frame.iloc[k] for frame, k in zip((left, right), selected)]
        record.append(
            dict(
                seed=seed,
                Q2_id=int(c.id),
                Q2_formula=c.formula,
                Q2_V=float(c.lower_V),
                Q3_id=int(d.id),
                Q3_formula=d.formula,
                Q3_V=float(d.lower_V),
                solver_seconds=end,
                feasible_raw_states=feasible,
                SDK_calls=1,
            )
        )
        np.savez_compressed(OUT / f"{kind}_{seed}_spins.npz", spins=spins)
    np.savez_compressed(
        OUT / f"{kind}_matrix.npz",
        matrix=matrix,
        q2_bits=loc[0],
        q3_bits=loc[1],
        q2_ids=left.id.to_numpy(),
        q3_ids=right.id.to_numpy(),
    )
    for tag, run in [("NO2", a), ("extra", b)]:
        run[0].to_csv(OUT / f"{kind}_{tag}.csv", index=False)
        pd.DataFrame(run[1]).to_csv(
            OUT / f"{kind}_{tag}_trace.csv", index=False
        )
    pd.DataFrame(record).to_csv(OUT / f"{kind}_trials.csv", index=False)
    return dict(
        pool=kind,
        results=record,
        total_paths=a[2] + b[2],
        full_paths=len(q3) * 1400,
        candidates=len(q3),
        exact_scores=int(a[0].exact.sum() + b[0].exact.sum()),
        spins=len(matrix),
        max_coefficient=int(np.abs(matrix.astype(int)).max()),
        screen_seconds=prep,
        Q2_dictionary=len(left),
        Q3_dictionary=len(right),
    )


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    selection = json.loads((CHEM / "summary.json").read_text(encoding="utf-8"))
    if not selection["promoted"]:
        raise ValueError("Chemistry challenger did not pass promotion")
    train, val, hidden = [
        load(name)
        for name in (
            "02_castelli_train.csv",
            "03_castelli_val.csv",
            "04_castelli_test_holdout.csv",
        )
    ]
    with threadpool_limits(limits=4):
        stored_02 = joblib.load(CHEM / "chemistry_02.joblib")
        prior = RESULTS / "problem1"
        active_02 = {
            "weight": selection["weight"],
            "chem": stored_02,
            "original": joblib.load(prior / "selected_train_only.joblib"),
        }
        key = pd.read_csv(CHEM / "validation.csv").set_index("id").candidate.loc[
            val.id
        ]
        if not np.allclose(score(active_02, val), key, rtol=0, atol=TOL):
            raise ValueError(
                "Independent 03 inference differs from saved candidate predictions"
            )
        saved = pd.read_csv(CHEM / "candidate_holdout.csv").set_index("id")
        if not saved.index.equals(pd.Index(hidden.id)) or not np.allclose(
            score(active_02, hidden), saved.V_pred, rtol=0, atol=TOL
        ):
            raise ValueError(
                "Independent 04 re-prediction differs from promoted candidate file"
            )
        resample = pd.read_csv(CHEM / "validation.csv").rename(
            columns={"frozen": "before", "candidate": "V_pred"}
        )
        conditional_interval = paired_group_checks(resample, CHEM)
        features = ChemistryFeatures(set(train.A) | set(train.B))
        chemistry = fit_ensemble(
            pd.concat([train, val], ignore_index=True), features
        )
        refit = {
            "weight": selection["weight"],
            "chem": {"model": chemistry, "features": features},
            "original": joblib.load(prior / "selected_refit_02_03.joblib"),
        }
        joint = [solve_pool(kind, refit) for kind in ("full", "blind")]
        plans = load(POOLS[(3, "full")])[
            ["id", "A", "B", "X", "formula"]
        ].copy()
        plans["V_pred"] = score(refit, plans)
    check_joint_results(joint, plans.set_index("id").V_pred, output=OUT)
    plans.to_csv(OUT / "reference.csv", index=False)
    joblib.dump(refit, OUT / "chemistry_0203.joblib")
    save_json(
        OUT / "summary.json",
        {
            "pools": joint,
            "trial_count": 6,
            "individual_minima_verified": 12,
            "validation_pair_bootstrap": conditional_interval,
            "weight": selection["weight"],
            "prediction_sha256": hashlib.sha256(
                (CHEM / "candidate_holdout.csv").read_bytes()
            ).hexdigest(),
            "training_files": {
                "prediction": "02_castelli_train.csv",
                "optimization": [
                    "02_castelli_train.csv",
                    "03_castelli_val.csv",
                ],
            },
        },
    )
    print("Resampling", conditional_interval, flush=True)
    for j in joint:
        print(
            j["pool"],
            j["results"][0],
            j["total_paths"],
            j["full_paths"],
            j["exact_scores"],
            j["spins"],
            flush=True,
        )


if __name__ == "__main__":
    main()
