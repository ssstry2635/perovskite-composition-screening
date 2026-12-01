"""Prepare the source listings used in the computational appendix."""
import ast
import hashlib
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ASSETS = ROOT / "paper/assets"
GROUPS = {
    "Data and prediction": (
        "data_utils", "prepare_data", "train_surrogate", "evaluate_surrogate",
        "compare_ensemble", "fit_chemistry_surrogate",
    ),
    "Candidate optimization and figures": (
        "optimization_utils", "precision_checks", "optimize_joint",
        "analyze_results", "plot_results",
    ),
}


def listing(source):
    original = source.read_text(encoding="utf-8")
    ast.parse(original, filename=str(source))
    shown = original.encode("ascii", "backslashreplace").decode("ascii")
    relative = f"../code/{source.name}"
    if not original.isascii():
        target = ASSETS / "listings" / source.name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(shown, encoding="ascii")
        relative = f"assets/listings/{source.name}"
    row = {
        "file": source.name,
        "source_sha256": hashlib.sha256(source.read_bytes()).hexdigest(),
        "listing": relative,
        "lines": len(original.splitlines()),
        "display_sha256": hashlib.sha256(shown.encode("ascii")).hexdigest(),
    }
    return relative, row


def main():
    sources = {path.stem: path for path in (ROOT / "code").glob("*.py")}
    lines = []
    manifest = []
    for title, names in GROUPS.items():
        lines.append(r"\subsection{" + title + "}")
        for name in names:
            relative, row = listing(sources[name])
            lines.append(r"\par\medskip\noindent\texttt{\detokenize{" + row["file"] + r"}}\par\nobreak")
            lines.append(
                r"\VerbatimInput[breaklines,breakanywhere,breaksymbolleft={},"
                r"fontsize=\footnotesize,baselinestretch=0.96,numbers=left,numbersep=4pt,frame=single]{"
                + relative + "}"
            )
            manifest.append(row)
    (ASSETS / "source_listings.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")
    (ASSETS / "source_listings.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"Prepared {len(manifest)} files, {sum(row['lines'] for row in manifest):,} lines.")


if __name__ == "__main__":
    main()
