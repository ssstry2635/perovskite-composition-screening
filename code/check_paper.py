"""Check page structure, cross-references, and the computational appendix."""
from pathlib import Path
import hashlib
import json
import re

from pypdf import PdfReader

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
TEAM = "apmcm26309065"
EXPECTED_SOURCES = {
    "data_utils.py", "prepare_data.py", "train_surrogate.py", "evaluate_surrogate.py",
    "compare_ensemble.py", "fit_chemistry_surrogate.py", "optimization_utils.py",
    "precision_checks.py", "optimize_joint.py", "analyze_results.py", "plot_results.py",
}
HEADER = re.compile(rf"Team\s*#\s*{TEAM}\s+Page\s+(\d+)\s+of\s+(\d+)")


def digest(data):
    return hashlib.sha256(data).hexdigest()


def main():
    path = PAPER / "main.pdf"
    pdf = PdfReader(path)
    texts = [page.extract_text() or "" for page in pdf.pages]
    count = len(texts)
    for number, page in enumerate(texts, 1):
        first = next((line.strip() for line in page.splitlines() if line.strip()), "")
        match = HEADER.fullmatch(first)
        if match is None or tuple(map(int, match.groups())) != (number, count):
            raise ValueError(f"Unexpected page header on page {number}")
    if TEAM not in texts[0] or "Problem Chosen: D" not in texts[0]:
        raise ValueError("The summary page has the wrong identifiers")
    if not re.search(r"^\s*Contents\s*$", texts[1], re.MULTILINE):
        raise ValueError("The second page is not the contents")

    appendix_start = next(
        i for i, page in enumerate(texts)
        if i > 2 and "Computational Environment and Reproduction" in " ".join(page.split())
    )
    if appendix_start > 25:
        raise ValueError("The main text exceeds the page allowance")
    body = "\n".join(texts[:appendix_start])
    headings = (
        ("I", "Introduction and Problem Analysis"),
        ("II", "Data, Definitions and Assumptions"),
        ("III", "Problem 1: Composition-Based Surrogate Modeling"),
        ("IV", "Problems 2 and 3: Equivalent Quadratic Binary Models"),
        ("V", "Coefficient Precision and Integer Encoding"),
        ("VI", "Certified Joint Solution with the Chemistry-Augmented Surrogate"),
        ("VII", "Results and Discussion"),
        ("VIII", "References"),
    )
    for numeral, title in headings:
        pattern = rf"^\s*{numeral}\s*\.\s*" + r"\s+".join(map(re.escape, title.split()))
        if not all(re.search(pattern, part, re.MULTILINE) for part in (texts[1], body)):
            raise ValueError(f"Heading mismatch: {title}")

    main_tex = (PAPER / "main.tex").read_text(encoding="utf-8")
    inputs = re.findall(r"\\input\{([^}]+)\}", main_tex)
    active_tex = "\n".join((PAPER / f"{name}.tex").read_text(encoding="utf-8") for name in inputs)
    for figure in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", active_tex):
        if not (PAPER / figure).is_file():
            raise ValueError(f"Missing figure: {figure}")

    manifest = json.loads((PAPER / "assets/source_listings.json").read_text(encoding="utf-8"))
    if {row["file"] for row in manifest} != EXPECTED_SOURCES or len(manifest) != len(EXPECTED_SOURCES):
        raise ValueError("The source appendix does not match the reported workflow")
    total_lines = 0
    appendix = "\n".join(texts[appendix_start:])
    for row in manifest:
        source = ROOT / "code" / row["file"]
        original = source.read_text(encoding="utf-8")
        display = (PAPER / row["listing"]).read_text(encoding="ascii")
        if digest(source.read_bytes()) != row["source_sha256"]:
            raise ValueError(f"Outdated source hash: {source.name}")
        if digest(display.encode("ascii")) != row["display_sha256"]:
            raise ValueError(f"Outdated source listing: {source.name}")
        if not re.search(rf"^\s*{re.escape(source.name)}\s*$", appendix, re.MULTILINE):
            raise ValueError(f"Source file missing from the PDF: {source.name}")
        total_lines += len(original.splitlines())

    result = {
        "paper_sha256": digest(path.read_bytes()),
        "total_pages": count,
        "pages_before_appendix": appendix_start,
        "body_pages": appendix_start - 2,
        "appendix_start_page": appendix_start + 1,
        "body_labels_match_contents": True,
        "source_files": len(manifest),
        "source_lines": total_lines,
    }
    output = ROOT / "reports/paper_checks.json"
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print(output.read_text(encoding="utf-8"), end="")


if __name__ == "__main__":
    main()
