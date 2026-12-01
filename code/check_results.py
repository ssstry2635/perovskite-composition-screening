"""Check the saved predictions, optimization results, and manuscript numbers."""
from pathlib import Path
import hashlib
import json
import re

import numpy as np
import pandas as pd
from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
POOLS = {
    (2, "full"): "07_castelli_q2_pool.csv",
    (2, "blind"): "11_castelli_q2_pool_blind.csv",
    (3, "full"): "08_castelli_q3_pool.csv",
    (3, "blind"): "12_castelli_q3_pool_blind.csv",
}


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    active_dir = ROOT / "results/optimization/chemistry_joint"
    active = read_json(active_dir / "joint_checks.json")
    trials = read_json(active_dir / "summary.json")
    data = ROOT / read_json(ROOT / "data_source.json")["directory"]
    hidden = pd.read_csv(data / "04_castelli_test_holdout.csv")
    prediction_file = ROOT / "results/problem1/chemistry/candidate_holdout.csv"
    predictions = pd.read_csv(prediction_file)
    prediction_hash = hashlib.sha256(prediction_file.read_bytes()).hexdigest()
    if not predictions.drop(columns="V_pred").equals(hidden):
        raise ValueError("Prediction rows are not aligned with the blind test set")
    if len(predictions) != 3703 or not np.isfinite(predictions.V_pred).all() or predictions.V_pred.lt(0).any():
        raise ValueError("Invalid prediction count or value")
    if prediction_hash != trials["prediction_sha256"]:
        raise ValueError("Prediction digest differs from the optimization record")

    reference = pd.read_csv(active_dir / "reference.csv").set_index("id").V_pred
    for solution in active["solutions"]:
        problem, pool = solution["problem"], solution["pool"]
        allowed = pd.read_csv(data / POOLS[(problem, pool)])
        if solution["id"] not in set(allowed.id):
            raise ValueError("Selected composition is outside the official pool")
        expected = float(reference.loc[allowed.id].min())
        if not np.isclose(expected, solution["score"], rtol=0, atol=1e-10):
            raise ValueError("Selected composition differs from the reference minimum")
        with np.load(active_dir / f"{pool}_matrix.npz") as saved:
            matrix = saved["matrix"]
            if not np.array_equal(matrix, matrix.T) or np.diag(matrix).any():
                raise ValueError("Invalid joint Ising matrix")
            if not np.array_equal(matrix, np.rint(matrix)) or matrix.min() < -128 or matrix.max() > 127:
                raise ValueError("Joint coefficients exceed signed eight-bit range")
            saved_pool = next(item for item in trials["pools"] if item["pool"] == pool)
            for trial in saved_pool["results"]:
                spins = np.load(active_dir / f"{pool}_{trial['seed']}_spins.npz")["spins"]
                if spins.shape[1] != len(matrix) or not np.isin(spins, [-1, 1]).all():
                    raise ValueError("Invalid saved solver spins")
    if not active["passed"] or active["trial_count"] != 6 or active["verified_optima"] != 12:
        raise ValueError("The joint optimization audit is incomplete")

    paper = ROOT / "paper"
    pdf = PdfReader(paper / "main.pdf")
    texts = [page.extract_text() or "" for page in pdf.pages]
    body = "\n".join(texts)
    macros = (paper / "assets/chem_macros.tex").read_text(encoding="utf-8")
    validation = active["validation"]
    for key in ("rmse", "selection_score"):
        value = f"{validation[key]:.4f}"
        if value not in macros or value not in body:
            raise ValueError("Validation metrics differ between results and paper")
    for solution in active["solutions"]:
        if f"{solution['score']:.6f}" not in body:
            raise ValueError("An optimization score is missing from the paper")
    if not all(f"{100 * row['saved']:.1f}%" in re.sub(r"\s+", "", body) for row in active["search"]):
        raise ValueError("Traversal savings are missing from the paper")

    main_tex = (paper / "main.tex").read_text(encoding="utf-8")
    inputs = re.findall(r"\\input\{(sections/[^}]+)\}", main_tex)
    sources = "\n".join((paper / f"{name}.tex").read_text(encoding="utf-8") for name in inputs)
    refs = (paper / "references.tex").read_text(encoding="utf-8")
    cited = {key for group in re.findall(r"\\cite\{([^}]+)\}", sources) for key in group.split(",")}
    listed = set(re.findall(r"\\bibitem\{([^}]+)\}", refs))
    if cited != listed:
        raise ValueError("Citations and bibliography entries differ")
    build_log = paper / "main.log"
    if build_log.exists():
        log = build_log.read_text(encoding="utf-8", errors="replace")
        if re.search(r"Overfull \\hbox|There were undefined references|LaTeX Error", log):
            raise ValueError("The LaTeX log contains an unresolved error")

    checks = {
        "technical_artifact_checks": "passed",
        "blind_prediction_rows": len(predictions),
        "holdout_sha256": prediction_hash,
        "solutions": active["solutions"],
        "joint_decoded_trials": active["trial_count"],
        "joint_optima_verified": active["verified_optima"],
        "pdf_total_pages": len(pdf.pages),
        "key_numbers_match": True,
        "references_match": True,
        "numbered_equation_blocks": sources.count(r"\begin{equation}"),
        "PDF_sha256": hashlib.sha256((paper / "main.pdf").read_bytes()).hexdigest(),
    }
    output = ROOT / "reports/checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(checks, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
