"""Shared tree bounds, joint QUBO construction, and solution verification."""

import time

import kaiwu as kw
import numpy as np
import pandas as pd

from data_utils import RESULTS, SEED, load, save_json
from train_surrogate import metrics

POOLS = {(2, "full"): "07_castelli_q2_pool.csv", (2, "blind"): "11_castelli_q2_pool_blind.csv",
         (3, "full"): "08_castelli_q3_pool.csv", (3, "blind"): "12_castelli_q3_pool_blind.csv"}
TOL = 1e-10


class Stream:
    """A sequence of exact tree contributions and a lower bound for the tail."""

    def __init__(self, evaluators, leaves, baseline, weight, by_span):
        lower = np.array([value.min() for value in leaves])
        upper = np.array([value.max() for value in leaves])
        order = np.argsort(-(upper-lower), kind="stable") if by_span else np.arange(len(lower))
        self.trees = [evaluators[j] for j in order]
        self.tail = np.r_[np.cumsum(lower[order][::-1])[::-1], 0.]
        self.baseline = baseline
        self.weight = weight

    def state(self, rows):
        return Prefix(self, rows)


class Prefix:
    def __init__(self, stream, rows):
        self.stream = stream
        self.depth = np.zeros(rows, dtype=int)
        self.total = np.zeros(rows)

    def advance(self, rows, target, features):
        if not len(rows):
            return
        previous = self.depth[rows[0]]
        if not np.all(self.depth[rows] == previous) or not previous <= target <= len(self.stream.trees):
            raise ValueError("Unexpected depth transition")
        for evaluate in self.stream.trees[previous:target]:
            self.total[rows] += evaluate(features)
        self.depth[rows] = target

    def bound(self):
        return np.clip(self.stream.baseline + self.stream.weight * (self.total + self.stream.tail[self.depth]), 0., 10.)


def build_joint(scores):
    ranks = [np.unique(array, return_inverse=True)[1] for array in scores]
    bits = [kw.core.ndarray(len(level), name, kw.core.Binary) for name, level in zip(("q2", "q3"), ranks)]
    polynomial = sum(kw.core.quicksum(int(d) * bit for d, bit in zip(level, vector)) + (vector.sum()-1)**2
                     for vector, level in zip(bits, ranks))
    model = kw.core.QuboModel(polynomial)
    dictionary = model.get_variables()
    indices = [np.array([dictionary[next(iter(bit.get_variables()))] for bit in vector]) for vector in bits]
    h, bias = kw.core.qubo_matrix_to_ising_matrix(model.get_matrix())
    scaled = 4*h
    expected = np.zeros(h.shape, dtype=int)
    for index, level in zip(indices, ranks):
        expected[np.ix_(index, index)] = -1
        expected[index, index] = 0
        expected[-1, index] = expected[index, -1] = -(level + len(index)-2)
    if not np.array_equal(expected, scaled) or scaled.min() < -128 or scaled.max() > 127:
        raise ValueError("Joint matrix disagrees with exact 8-bit block construction")
    for i, a in enumerate(indices[0]):
        states = -np.ones((len(indices[1]), len(scaled)), dtype=float)
        states[:, a] = 1
        states[np.arange(len(states)), indices[1]] = 1
        states[:, -1] = 1
        energy = -np.einsum("ni,ij,nj->n", states, scaled, states) + 4*(bias+model.get_offset())
        if not np.array_equal(energy, 4*(ranks[0][i] + ranks[1])):
            raise ValueError("Joint energy differs from direct sum at a two-choice assignment")
    return scaled.astype(np.int8), indices


def run_solver(matrix, indices, score_arrays, seed):
    amp = int(np.abs(matrix.astype(int)).max())
    sdk = kw.classical.SimulatedAnnealingOptimizer(initial_temperature=amp*2, alpha=.95,
                                                   cutoff_temperature=amp*1e-5, iterations_per_t=40,
                                                   size_limit=128, rand_seed=seed, process_num=1)
    spins = np.atleast_2d(sdk.solve(matrix))
    if spins.shape[1] != len(matrix) or not np.isin(spins, [-1, 1]).all():
        raise ValueError("Joint solver output has invalid shape or spin values")
    bits = [(1+spins[:, ids]*spins[:, -1, None])//2 for ids in indices]
    mask = (bits[0].sum(axis=1) == 1) & (bits[1].sum(axis=1) == 1)
    decoded = [np.argmax(item[mask], axis=1) for item in bits]
    if not mask.any():
        raise ValueError("No jointly feasible SDK return")
    # Both local minima must occur in the same actual SDK return.
    minimums = np.array([arr.min() for arr in score_arrays])
    objectives = np.column_stack([arr[p] for arr, p in zip(score_arrays, decoded)])
    simultaneous = np.flatnonzero(np.all(np.isclose(objectives, minimums, atol=TOL, rtol=0), axis=1))
    if not len(simultaneous):
        raise ValueError("Joint return did not attain both certified minima")
    return [items[simultaneous[0]] for items in decoded], spins, int(mask.sum())


def paired_group_checks(validation, output):
    groups = [np.asarray(index) for index in validation.groupby(["A", "B"]).indices.values()]
    rng = np.random.default_rng(SEED)
    value = validation.V.to_numpy()
    base = validation.before.to_numpy()
    challenger = validation.V_pred.to_numpy()
    records = []
    for _ in range(240):
        positions = np.concatenate([groups[j] for j in rng.integers(0, len(groups), len(groups))])
        old = metrics(value[positions], base[positions])
        new = metrics(value[positions], challenger[positions])
        records.append({"rmse_reduction": old["rmse"]-new["rmse"], "ndcg_gain": new["selection_score"]-old["selection_score"],
                        "hits_gain": new["top50_hits_V_lt_1"]-old["top50_hits_V_lt_1"]})
    trial = pd.DataFrame(records)
    trial.to_csv(output/"validation_group_bootstrap.csv", index=False)
    return {col: trial[col].quantile([.025, .5, .975]).to_list() for col in trial}


def check_joint_results(summary, oracle, output):
    for pool in summary:
        kind = pool["pool"]
        domains = [load(POOLS[(q, kind)]).set_index("id") for q in (2, 3)]
        a, b = [pd.read_csv(output/f"{kind}_{branch}.csv").set_index("id") for branch in ("NO2", "extra")]
        both = pd.concat([a, b])
        if set(a.index) != set(domains[0].index) or not both.index.is_unique or set(both.index) != set(domains[1].index):
            raise ValueError("Saved certificates omit official candidates")
        for part in (a, b):
            val = oracle.loc[part.index]
            if (part.lower_V.gt(val+TOL).any() or not np.allclose(part.lower_V[part.exact], val[part.exact], atol=TOL, rtol=0)
                    or part.lower_V[~part.exact].le(val.min()).any()):
                raise ValueError("Partial penalty certificate is wrong")
        ref = [oracle.loc[d.index].min() for d in domains]
        with np.load(output/f"{kind}_matrix.npz") as mapfile:
            matrix = mapfile["matrix"]
            pos = [mapfile[f"q{q}_bits"] for q in (2, 3)]
            ids = [mapfile[f"q{q}_ids"] for q in (2, 3)]
        if matrix.dtype != np.int8 or not np.array_equal(matrix, matrix.T) or np.any(matrix[np.ix_(*pos)]):
            raise ValueError("Matrix violates signed 8-bit block structure")
        for trial in pool["results"]:
            with np.load(output/f"{kind}_{trial['seed']}_spins.npz") as payload:
                spins = payload["spins"]
            bits = [(1+spins[:, i]*spins[:, -1,None])//2 for i in pos]
            good = (bits[0].sum(axis=1)==1)&(bits[1].sum(axis=1)==1)
            actual = [domain[bit[good].argmax(axis=1)] for bit, domain in zip(bits, ids)]
            if not np.any((actual[0]==trial["Q2_id"])&(actual[1]==trial["Q3_id"])):
                raise ValueError("The same raw SDK row does not contain both reported decisions")
            for q, target, universe in zip((2, 3), ref, domains):
                if (trial[f"Q{q}_id"] not in universe.index or not np.isclose(trial[f"Q{q}_V"], target, rtol=0, atol=TOL)
                        or not np.isclose(oracle.loc[trial[f"Q{q}_id"]], target, rtol=0, atol=TOL)):
                    raise ValueError("Reported solution misses an enumeration optimum")
        pool["independent_minima"] = [float(x) for x in ref]
        pool["independent_checks_passed"] = True
