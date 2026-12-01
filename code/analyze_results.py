"""Validate chemistry predictions and joint solutions, and plot grouped comparisons."""

import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_utils import RESULTS, load, save_json
from train_surrogate import metrics
from plot_results import BLUE, ORANGE, TEAL, STYLE, panel, save
from optimize_joint import OUT as JOINT
from fit_chemistry_surrogate import OUT as CHEM, ChemistryFeatures
from optimization_utils import check_joint_results

FUSION = RESULTS / "problem1/fusion"


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def check_holdout(cases):
    frames = [
        load(n)
        for n in (
            "02_castelli_train.csv",
            "03_castelli_val.csv",
            "04_castelli_test_holdout.csv",
        )
    ]
    domains = [
        set(g[["A", "B"]].itertuples(index=False, name=None)) for g in frames
    ]
    if (
        domains[0] & domains[1]
        or domains[0] & domains[2]
        or domains[1] & domains[2]
    ):
        raise ValueError("Official group split was violated")
    pred = pd.read_csv(CHEM / "candidate_holdout.csv")
    if (
        not frames[2].equals(pred.drop(columns="V_pred"))
        or pred.id.nunique() != 3703
        or not np.isfinite(pred.V_pred).all()
        or pred.V_pred.lt(0).any()
    ):
        raise ValueError(
            "Active Q1 holdout file must match official composition records"
        )
    if (
        hashlib.sha256((CHEM / "candidate_holdout.csv").read_bytes()).hexdigest()
        != cases["prediction_sha256"]
    ):
        raise ValueError("Holdout file digest differs from independent rerun")
    f = ChemistryFeatures(set(frames[0].A) | set(frames[0].B))
    if (
        f.descriptors("Na", "Ti", "FO2")[0] != 5
        or f.descriptors("Na", "Ti", "FO2")[17] != 0
        or f.descriptors("Li", "Cs", "O3")[17] != 4
    ):
        raise ValueError("Formal stoichiometry check failed")
    return pd.concat(frames[:2], ignore_index=True).set_index("id")


def main():
    chemistry = read(CHEM / "summary.json")
    cases = read(JOINT / "summary.json")
    train_data = check_holdout(cases)
    ref = pd.read_csv(JOINT / "reference.csv").set_index("id").V_pred
    check_joint_results(cases["pools"], ref, output=JOINT)
    val = pd.read_csv(CHEM / "validation.csv")
    checked = metrics(val.V, val.candidate)
    if not chemistry["promoted"] or any(
        abs(checked[k] - chemistry["validation_candidate"][k]) > 1e-10
        for k in checked
    ):
        raise ValueError("Active Q1 metrics cannot be reproduced")
    paths = []
    solutions = []
    excess = 0.
    for row in cases["pools"]:
        kind = row["pool"]
        check = pd.concat(
            [
                pd.read_csv(JOINT / f"{kind}_{part}.csv")
                for part in ("NO2", "extra")
            ],
            ignore_index=True,
        )
        depths = check.filter(regex="_depth$")
        if (
            depths.to_numpy().sum() != row["total_paths"]
            or len(check) * 1400 != row["full_paths"]
            or int(check.exact.sum()) != row["exact_scores"]
            or not depths.loc[check.exact].eq(350).all().all()
        ):
            raise ValueError("Cost or exact-case count mismatch")
        excess = max(
            excess, float((check.lower_V - ref.loc[check.id].to_numpy()).max())
        )
        with np.load(JOINT / f"{kind}_matrix.npz") as raw:
            matrix = raw["matrix"]
            if np.any(matrix.diagonal()) or not np.array_equal(matrix, matrix.T):
                raise ValueError(
                    "Signed 8-bit matrix is not symmetric with zero diagonal"
                )
            for q in (2, 3):
                ids = raw[f"q{q}_ids"]
                bits = raw[f"q{q}_bits"]
                ranks = np.unique(
                    ref.loc[ids].to_numpy(), return_inverse=True
                )[1]
                if not np.array_equal(
                    matrix[bits, -1], -(ranks + len(bits) - 2)
                ):
                    raise ValueError(
                        "SDK coefficients differ from exact active rank fields"
                    )
        trial = row["results"][0]
        for q in (2, 3):
            ident = trial[f"Q{q}_id"]
            observed = train_data.loc[ident] if ident in train_data.index else None
            solutions.append(
                {
                    "pool": kind,
                    "problem": q,
                    "id": ident,
                    "formula": trial[f"Q{q}_formula"],
                    "score": trial[f"Q{q}_V"],
                    "observed": (
                        float(observed.V) if observed is not None else None
                    ),
                    "public_physics": (
                        {
                            k: float(observed[k])
                            for k in ["e_form", "gap", "vbm", "cbm"]
                        }
                        if observed is not None
                        else None
                    ),
                }
            )
        paths.append(
            {
                "pool": kind,
                "scored": row["exact_scores"],
                "count": row["candidates"],
                "saved": 1 - row["total_paths"] / row["full_paths"],
                "spins": row["spins"],
                "max_coefficient": row["max_coefficient"],
                "calls": 1,
                "paths_measured": row["total_paths"],
                "paths_full": row["full_paths"],
                "screen_seconds": row["screen_seconds"],
                "median_sdk_seconds": float(
                    np.median([t["solver_seconds"] for t in row["results"]])
                ),
            }
        )
    baseline = chemistry["validation_baseline"]
    grouping = cases["validation_pair_bootstrap"]
    joined = val.merge(
        pd.read_csv(FUSION / "validation.csv")[["id", "V_pred"]],
        on="id",
        validate="one_to_one",
    )
    with plt.rc_context(STYLE):
        fig, (a, b) = plt.subplots(
            1, 2, figsize=(7.25, 2.64), layout="constrained"
        )
        panel(a, "a", "Near-target retrieval on the validation set")
        target = joined.V.to_numpy() < 1
        k = np.arange(1, 151)
        for column, label, color, lin in [
            ("frozen", "Direct", BLUE, "--"),
            ("V_pred", "Property/penalty", ORANGE, "-."),
            ("candidate", "Chemistry", TEAL, "-"),
        ]:
            hits = np.cumsum(
                target[np.argsort(joined[column].to_numpy(), kind="stable")]
            )[: len(k)]
            a.step(
                k,
                hits,
                where="post",
                color=color,
                ls=lin,
                lw=1.35,
                label=label,
            )
            a.scatter(50, hits[49], s=14, color=color)
        a.set(
            xlabel="Candidate-check budget",
            ylabel="Validation hits ($V<1$)",
            xlim=(0, 151),
            ylim=(0, 28),
        )
        a.legend(loc="lower right", fontsize=7.5)
        panel(b, "b", "Grouping preserves the ranking gain", grid="x")
        cv = pd.read_csv(CHEM / "grouped_metrics.csv")
        for j, (_, g) in enumerate(cv.groupby("fold")):
            r = g.set_index("weight").selection_score
            b.plot(
                [r.loc[0.], r.loc[chemistry["weight"]]],
                [j, j],
                color="#9DB0C2",
                lw=1.2,
            )
            b.scatter(
                r.loc[0.],
                j,
                color=BLUE,
                marker="o",
                s=23,
                label="Direct" if not j else None,
                zorder=3,
            )
            b.scatter(
                r.loc[chemistry["weight"]],
                j,
                color=TEAL,
                marker="D",
                s=24,
                label="Chemistry" if not j else None,
                zorder=4,
            )
        b.set(
            xlabel="Mean NDCG@50 and @100",
            yticks=range(4),
            yticklabels=["Fold 1", "Fold 2", "Fold 3", "Fold 4"],
            ylim=(3.5, -.5),
            xlim=(0, 1),
        )
        b.legend(loc="lower left", fontsize=7.5)
        save(fig, "fig_chemistry_validation")
    save_json(
        JOINT / "joint_checks.json",
        {
            "passed": True,
            "solutions": solutions,
            "search": paths,
            "max_bound_excess": excess,
            "trial_count": 6,
            "verified_optima": 12,
            "prediction_rows": 3703,
            "validation": checked,
            "baseline": baseline,
            "bootstrap": grouping,
            "weights": [1 - chemistry["weight"], chemistry["weight"]],
        },
    )
    save_json(
        RESULTS / "main_results.json",
        {
            "validation": checked,
            "solutions": solutions,
            "search": paths,
            "prediction_rows": 3703,
        },
    )
    print(
        {"solutions": solutions, "search": paths, "bootstrap": grouping},
        flush=True,
    )


if __name__ == "__main__":
    main()
