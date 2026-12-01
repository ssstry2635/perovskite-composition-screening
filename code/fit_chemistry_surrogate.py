"""Test composition-only nominal charge and electronic descriptors on official splits."""

import json
import time

import joblib
import numpy as np
import pandas as pd
from threadpoolctl import threadpool_limits

from data_utils import CompositionFeatures, GROUP, RESULTS, X_COUNTS, load, save_json
from train_surrogate import fit_model, metrics, predict

OUT = RESULTS / "problem1/chemistry"
WEIGHTS = (.35, .65, 1.)
ANIONS = ("O", "N", "F", "S")


class ChemistryFeatures(CompositionFeatures):
    def __init__(self, elements):
        super().__init__(elements)
        table = json.loads((RESULTS/"element_reference/periodic_properties.json").read_text(encoding="utf-8"))["elements"]
        self.chi = {symbol: float(table[symbol]["X"]) for symbol in [*self.elements, *ANIONS]}
        from ase.data import atomic_numbers, covalent_radii
        self.anion_radius = np.array([covalent_radii[atomic_numbers[s]] for s in ANIONS])
        self.anion_chi = np.array([self.chi[s] for s in ANIONS])
        self.states = {}
        self.electronic = {}
        for symbol in self.elements:
            item = table[symbol]
            common = tuple(sorted({state for state in item.get("Common oxidation states", []) if state > 0}))
            extended = tuple(sorted({state for state in item.get("ICSD oxidation states", []) if state > 0}|set(common)))
            if not common:
                common = extended or tuple(state for state in item["Oxidation states"] if state > 0)
            if not common:
                raise ValueError(f"Missing positive oxidation state for {symbol}")
            self.states[symbol] = (common, extended or common)
            self.electronic[symbol] = np.asarray([self.chi[symbol], *item["Ionization energies"][:3]])
        self.cache = {}

    def descriptors(self, a, b, x):
        key = (a, b, x)
        if key in self.cache:
            return self.cache[key]
        counts = np.array(X_COUNTS[x])
        demand = float(counts @ [2, 3, 1, 2])
        anion_x = float(counts @ self.anion_chi / 3)
        anion_r = float(counts @ self.anion_radius / 3)
        ra, rb = self.atomic[a][2], self.atomic[b][2]
        numeric = [demand, anion_x-self.chi[a], anion_x-self.chi[b], (ra+anion_r)/(2**.5*(rb+anion_r)), rb/anion_r]
        numeric += [*self.electronic[a], *self.electronic[b], *(self.electronic[a]-self.electronic[b])]
        for a_states, b_states in zip(self.states[a], self.states[b]):
            charges_a = np.asarray(a_states)
            charges_b = np.asarray(b_states)
            mismatch = np.abs(charges_a[:, None]+charges_b[None, :]-demand)
            balanced = mismatch == 0
            closest = mismatch == mismatch.min()
            valence_b = np.broadcast_to(charges_b, closest.shape)[closest]
            group_b = GROUP[b]
            empty_full = (group_b >= 3 and group_b <= 12) and np.isin(group_b-valence_b, [0, 10]).any()
            numeric.extend([float(mismatch.min()), int(balanced.sum()), float(balanced.mean()),
                            float(valence_b.mean()), int(empty_full)])
        score = np.array(numeric, dtype=float)
        self.cache[key] = score
        return score

    def transform(self, frame, kind="numeric"):
        extra = np.stack([self.descriptors(a, b, x) for a,b,x in frame[["A", "B", "X"]].itertuples(index=False, name=None)])
        return np.column_stack([super().transform(frame, kind), extra])


def combine(old, chemistry, weight):
    return np.expm1((1-weight)*np.log1p(old)+weight*np.log1p(chemistry))


def fit_ensemble(train, features):
    return {"ensemble": [fit_model(name, train, features) for name in ["extra_log", "hgb_weighted"]]}


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    train, val, blind = [load(n) for n in ["02_castelli_train.csv", "03_castelli_val.csv", "04_castelli_test_holdout.csv"]]
    ref = pd.read_csv(RESULTS/"problem1/robustness/grouped_oof.csv").set_index("id")
    if not ref.index.equals(pd.Index(train.id)) or not ref.groupby(["A", "B"]).fold.nunique().eq(1).all():
        raise ValueError("Official 02 OOF map is invalid")
    train = train.assign(fold=ref.fold.to_numpy())
    features = ChemistryFeatures(set(train.A)|set(train.B))
    rows = []
    aligned_oof = train[["id", "A", "B", "X", "V", "fold"]].copy()
    with threadpool_limits(limits=4):
        for fold in sorted(train.fold.unique()):
            fit, test = train[train.fold.ne(fold)], train[train.fold.eq(fold)]
            candidate = predict(fit_ensemble(fit, features), test, features)
            aligned_oof.loc[test.index, "chemistry"] = candidate
            old = ref.loc[test.id, "published_ensemble"].to_numpy()
            for blend in (0., *WEIGHTS):
                rows.append({"fold": int(fold), "weight": blend, **metrics(test.V, combine(old, candidate, blend))})
            print(f"Charge feature fold {fold}: {time.perf_counter()-started:.1f}s", flush=True)
        trial = pd.DataFrame(rows)
        common = trial.groupby("weight")[["selection_score", "rmse", "top50_hits_V_lt_1"]].mean()
        admissible = common.drop(index=0.)
        acceptable = admissible[admissible.rmse <= 1.02*common.loc[0.,"rmse"]]
        selected = float((admissible if acceptable.empty else acceptable).sort_values("selection_score", ascending=False).index[0])
        model = fit_ensemble(train, features)
        old_val = pd.read_csv(RESULTS/"problem1/validation_predictions.csv").set_index("id").blend.loc[val.id].to_numpy()
        by_chem = predict(model, val, features)
        candidate = combine(old_val, by_chem, selected)
        a, b = metrics(val.V, old_val), metrics(val.V, candidate)
        promoted = bool(not acceptable.empty and common.loc[selected,"selection_score"] >= common.loc[0.,"selection_score"] + .005
                        and b["selection_score"] >= a["selection_score"] + .005 and b["rmse"] <= 1.02*a["rmse"]
                        and b["top50_hits_V_lt_1"] >= a["top50_hits_V_lt_1"])
        prior_path = RESULTS/"problem1/holdout_predictions_train_only.csv"
        prior_blind = pd.read_csv(prior_path).set_index("id")
        old_blind = prior_blind.V_pred.loc[blind.id].to_numpy()
        prediction = combine(old_blind, predict(model, blind, features), selected)
    val[["id", "A", "B", "X", "V"]].assign(frozen=old_val, chemistry=by_chem, candidate=candidate).to_csv(OUT/"validation.csv", index=False)
    blind.assign(V_pred=prediction).to_csv(OUT/"candidate_holdout.csv", index=False)
    trial.to_csv(OUT/"grouped_metrics.csv", index=False)
    aligned_oof.to_csv(OUT/"grouped_predictions.csv", index=False)
    if promoted:
        joblib.dump({"model": model, "features": features, "weight": selected}, OUT/"chemistry_02.joblib")
    save_json(OUT/"summary.json", {"weight": selected, "validation_baseline": a, "validation_candidate": b,
                                  "CV_baseline": common.loc[0.].to_dict(), "CV_candidate": common.loc[selected].to_dict(),
                                  "promoted": promoted,
                                  "promotion_rule": "mean NDCG gain >= .005 on grouped CV and validation, RMSE within 1.02 of baseline, validation hits@50 preserved",
                                  "element_data": "periodic_properties.json"})
    print(common.to_string(), flush=True)
    print({"promoted": promoted, "weight": selected,
           "validation_ndcg": b["selection_score"], "validation_rmse": b["rmse"],
           "validation_hits50": b["top50_hits_V_lt_1"],
           "seconds": round(time.perf_counter()-started, 2)}, flush=True)


if __name__ == "__main__":
    main()
