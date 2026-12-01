"""Compare quantized and unrounded energies on the stored finite domains."""
import itertools
import json

import kaiwu as kw
import numpy as np
import pandas as pd

from data_utils import RESULTS, save_json


def main():
    rows = []
    for problem, pool in itertools.product([2, 3], ["full", "blind"]):
        base = RESULTS / "optimization" / f"q{problem}_{pool}_8bit_P1.1"
        metadata = json.loads(
            base.parent.joinpath(base.name + ".json").read_text(encoding="utf-8")
        )
        matrices = np.load(str(base) + "_matrices.npz")
        coupling = -matrices["ising_supplied"]
        costs = matrices["target_table"]
        allowed = matrices["allowed"]
        k_count, na, nb = costs.shape
        u = kw.core.ndarray((k_count, na), "A", kw.core.Binary)
        v = kw.core.ndarray((k_count, nb), "B", kw.core.Binary)
        z = (
            kw.core.ndarray(k_count, "X", kw.core.Binary)
            if k_count > 1
            else None
        )
        order = metadata["ising_variable_order"]

        def index(variable):
            return order[next(iter(variable.get_variables()))]

        zero_spin = -np.ones(len(coupling))
        zero_spin[-1] = 1
        empty_energy = float(zero_spin @ coupling @ zero_spin)
        linear = 2 * (coupling @ zero_spin + zero_spin @ coupling)
        energies = np.empty_like(costs)
        for k in range(k_count):
            ia = np.array([index(a) for a in u[k]])
            ib = np.array([index(b) for b in v[k]])
            energy = (
                empty_energy
                + linear[ia, None]
                + linear[ib][None, :]
            )
            energy += 4 * (
                np.diag(coupling)[ia, None]
                + np.diag(coupling)[ib][None, :]
                + coupling[np.ix_(ia, ib)]
                + coupling[np.ix_(ib, ia)].T
            )
            if z is not None:
                iz = index(z[k])
                energy += linear[iz] + 4 * coupling[iz, iz]
                energy += 4 * (
                    coupling[ia, iz][:, None]
                    + coupling[iz, ia][:, None]
                    + coupling[ib, iz][None, :]
                    + coupling[iz, ib][None, :]
                )
            energies[k] = energy

        minimum_legal = float(energies[allowed].min())
        original_errors = []
        rounded_errors = []
        samples = [
            (k, i, j)
            for k in range(k_count)
            for i, j in [(0, 0), (na // 2, nb // 2), (na - 1, nb - 1)]
        ]
        for k, i, j in samples:
            spin = zero_spin.copy()
            spin[index(u[k, i])] = 1
            spin[index(v[k, j])] = 1
            if z is not None:
                spin[index(z[k])] = 1
            rounded_errors.append(
                abs(float(spin @ coupling @ spin) - energies[k, i, j])
            )
            original = -matrices["ising_original"]
            original_energy = (
                float(spin @ original @ spin)
                + metadata["ising_conversion_offset"]
                + metadata["qubo_constant"]
            )
            expected = (
                costs[k, i, j] - metadata["normalization"]["origin"]
            ) / metadata["normalization"]["scale"]
            expected += metadata["penalty"] * (not allowed[k, i, j])
            original_errors.append(abs(original_energy - expected))

        if max(original_errors + rounded_errors) > 1e-8:
            raise ValueError("Ising energy comparison failed")
        minimizers = allowed & np.isclose(
            energies, minimum_legal, rtol=0, atol=1e-8
        )
        original_best = float(costs[allowed].min())
        best_quantized = float(costs[minimizers].min())
        rows.append({
            "problem": problem,
            "pool": pool,
            "illegal_zero_state_energy": empty_energy,
            "minimum_legal_quantized_energy": minimum_legal,
            "illegal_zero_beats_all_legal_states": (
                empty_energy < minimum_legal - 1e-8
            ),
            "quantized_legal_minimizer_count": int(minimizers.sum()),
            "best_original_cost_in_quantized_legal_minimizers": best_quantized,
            "original_table_minimum": original_best,
            "max_independent_energy_check_error": max(
                original_errors + rounded_errors
            ),
            "quantized_legal_optimum_original_cost_gap": (
                best_quantized - original_best
            ),
        })

    frame = pd.DataFrame(rows)
    frame.to_csv(
        RESULTS / "optimization/precision_energy_diagnosis.csv", index=False
    )
    save_json(RESULTS / "optimization/precision_energy_diagnosis.json", rows)
    print(frame.to_string(index=False))


if __name__ == "__main__":
    main()
