"""Validate source data integrity and official splits without training models."""
from pathlib import Path
import hashlib
import json

import numpy as np
import pandas as pd
from data_utils import DATA

ROOT = Path(__file__).resolve().parent.parent
OUT = ROOT / "results" / "data_audit"


def target_values(frame):
    deviations = np.column_stack([
        frame.e_form - 0.21, 1.4 - frame.gap, frame.gap - 3.1,
        5.73 - frame.vbm, frame.cbm - 4.5,
    ])
    return np.square(np.maximum(deviations, 0) / 0.5).sum(axis=1)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    hashes = json.loads((DATA / "sha256_public.json").read_text(encoding="utf-8"))
    hash_checks = {name: hashlib.sha256((DATA / name).read_bytes()).hexdigest() == expected
                   for name, expected in hashes.items()}
    if not all(hash_checks.values()):
        raise ValueError("Original data hash mismatch")
    tables = {name: pd.read_csv(DATA / name) for name in hashes if name.endswith(".csv")}
    train = tables["02_castelli_train.csv"]
    validation = tables["03_castelli_val.csv"]
    test = tables["04_castelli_test_holdout.csv"]
    splits = {"train": train, "validation": validation, "holdout": test}
    frames = pd.concat([train, validation, test], ignore_index=True)
    if len(frames) != 18928 or frames.duplicated(["A", "B", "X"]).any():
        raise ValueError("Candidate-space size or uniqueness mismatch")
    pair_sets = {name: set(zip(frame.A, frame.B)) for name, frame in splits.items()}
    if any(pair_sets[a] & pair_sets[b] for a, b in [("train", "validation"), ("train", "holdout"), ("validation", "holdout")]):
        raise ValueError("Official pair split overlaps")
    inferable = ["A", "B", "X", "a_eq_b"]
    holdout_fields = ["id", "formula", *inferable]
    if list(test.columns) != holdout_fields:
        raise ValueError("Unexpected blind-test columns")
    known_ids = set(train.id) | set(validation.id)
    hidden_ids = set(test.id)
    pool_rows = []
    for name, frame in tables.items():
        if "pool" in name:
            pool_rows.append({"file": name, "rows": len(frame),
                              "known_train_validation_ids": int(frame.id.isin(known_ids).sum()),
                              "hidden_holdout_ids": int(frame.id.isin(hidden_ids).sum()),
                              "X": ",".join(sorted(frame.X.unique()))})
    pd.DataFrame(pool_rows).to_csv(OUT / "candidate_pools.csv", index=False)
    summaries = []
    recomputation = {}
    for name, frame in splits.items():
        row = {"split": name, "rows": len(frame), "columns": len(frame.columns),
               "AB_pairs": len(pair_sets[name]), "missing_cells": int(frame.isna().sum().sum())}
        if "V" in frame:
            delta = np.abs(target_values(frame) - frame.V.to_numpy())
            recomputation[name] = float(delta.max())
            if delta.max() > 2e-5:
                raise ValueError("Target recomputation exceeds documented rounding error")
            row.update(V_zero=int(frame.V.eq(0).sum()), V_below_1=int(frame.V.lt(1).sum()),
                       gap_zero=int(frame.gap.eq(0).sum()), V_min=float(frame.V.min()))
        summaries.append(row)
    pd.DataFrame(summaries).to_csv(OUT / "split_summary.csv", index=False)
    dictionary = []
    for column in train:
        dictionary.append({"field": column, "dtype": str(train[column].dtype),
                           "present_in_blind_test": column in test,
                           "role": "model input" if column in inferable else
                           "identifier" if column in ["id", "formula"] else
                           "training target or property"})
    pd.DataFrame(dictionary).to_csv(OUT / "data_dictionary.csv", index=False)
    result = {"source_directory": str(DATA.relative_to(ROOT)), "hash_checks": hash_checks,
              "unique_candidates": len(frames), "A_levels": len(frames.A.unique()),
              "B_levels": len(frames.B.unique()), "X_levels": sorted(frames.X.unique()),
              "official_pair_splits_disjoint": True,
              "target_recomputation_max_abs_error": recomputation,
              "allowed_baseline_inputs": inferable,
              "status": "passed"}
    (OUT / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps({"status": result["status"], "unique_candidates": len(frames),
                      "output": "results/data_audit", "candidate_pools": pool_rows}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
