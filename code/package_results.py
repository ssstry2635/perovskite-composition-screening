"""Collect the paper, predictions, and supporting research files."""
from pathlib import Path
import hashlib
import json
import shutil
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / "output/final"
CODE_FILES = (
    "data_utils.py", "prepare_data.py", "train_surrogate.py", "evaluate_surrogate.py",
    "compare_ensemble.py", "fit_chemistry_surrogate.py", "optimization_utils.py",
    "precision_checks.py", "optimize_joint.py", "analyze_results.py", "plot_results.py",
    "source_files.py", "check_results.py", "check_paper.py",
    "package_results.py",
)
SECTIONS = (
    "1_introduction", "2_data_assumptions", "3_surrogate", "3c_chemistry_surrogate",
    "4_qubo", "5_precision", "6d_chemistry_solve", "7_evaluation", "A_reproducibility",
)
ASSETS = (
    "macros.tex", "chem_macros.tex", "model_table.tex", "surrogate_audit_table.tex",
    "surrogate_audit_text.tex", "chem_bootstrap_text.tex", "chem_models_table.tex",
    "chem_solutions_table.tex", "chem_work_table.tex", "source_listings.tex",
    "source_listings.json",
)
STYLED = (
    "model_table.tex", "surrogate_audit_table.tex", "chem_models_table.tex",
    "chem_solutions_table.tex", "chem_work_table.tex",
)


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    checks = json.loads((ROOT / "reports/checks.json").read_text(encoding="utf-8"))
    paper_checks = json.loads((ROOT / "reports/paper_checks.json").read_text(encoding="utf-8"))
    if checks["technical_artifact_checks"] != "passed":
        raise ValueError("Result checks have not passed")
    paper_hash = digest(ROOT / "paper/main.pdf")
    if paper_hash != checks["PDF_sha256"] or paper_hash != paper_checks["paper_sha256"]:
        raise ValueError("The paper changed after the checks")
    DEST.mkdir(parents=True, exist_ok=True)
    outputs = {
        "Dapmcm26309065.pdf": "paper/main.pdf",
        "Dapmcm26309065cns_待填写签名.pdf": "paper/control_sheet.pdf",
    }
    for target, source in outputs.items():
        shutil.copyfile(ROOT / source, DEST / target)
    predictions = DEST / "Dapmcm26309065_Q1_predictions.csv"
    shutil.copyfile(ROOT / "results/problem1/chemistry/candidate_holdout.csv", predictions)
    if digest(predictions) != checks["holdout_sha256"]:
        raise ValueError("Predictions changed after the checks")

    files = [ROOT / name for name in (
        "README.md", "requirements-kaiwu.lock.txt", "requirements-verification.txt", "data_source.json",
    )]
    files += [ROOT / "code" / name for name in CODE_FILES]
    files += [ROOT / "paper" / name for name in (
        "main.tex", "reading_copy.tex", "references.tex", "control_sheet.tex",
        "apmcmthesis.cls", "apmcmthesis.cfg", "template_source.md",
    )]
    files += [ROOT / "paper/sections" / f"{name}.tex" for name in SECTIONS]
    files += [ROOT / "paper/assets" / name for name in ASSETS]
    files += [ROOT / "paper/assets/styled" / name for name in STYLED]
    files += [path for path in (ROOT / "data").rglob("*") if path.is_file()]
    for directory, suffixes in (
        ("figures", {".pdf", ".svg", ".png", ".json", ".csv"}),
        ("results", {".json", ".csv", ".npz", ".txt"}),
    ):
        files += [path for path in (ROOT / directory).rglob("*") if path.is_file() and path.suffix in suffixes]
    files += [ROOT / "reports" / name for name in ("模型与假设.md", "结果说明.md", "环境配置.md", "checks.json", "paper_checks.json")]

    archive = DEST / "Dapmcm26309065fj.zip"
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as package:
        for path in sorted(set(files)):
            if not path.is_file():
                raise ValueError(f"Missing package input: {path}")
            relative = path.relative_to(ROOT).as_posix()
            if path.suffix.lower() in {".lic", ".joblib", ".pyc"} or ".venv" in relative or "__pycache__" in relative:
                raise ValueError(f"Excluded file reached the package: {relative}")
            package.write(path, relative)
    with zipfile.ZipFile(archive) as package:
        if package.testzip() is not None:
            raise ValueError("Archive CRC check failed")
        count = len(package.namelist())

    manifest = {
        "date": "2026-11-29",
        "team": "apmcm26309065",
        "problem": "D",
        "status": "complete",
        "technical_verification": "passed",
        "archive_entries": count,
        "total_pages": paper_checks["total_pages"],
        "source_files": paper_checks["source_files"],
        "files": [
            {"name": path.name, "bytes": path.stat().st_size, "sha256": digest(path)}
            for path in [*(DEST / name for name in outputs), predictions, archive]
        ],
    }
    (DEST / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
