"""Structural, syntax, no-CV, and separation-rule validation for Advanced_ML_Plus_Plus.ipynb."""

import ast
import json
from pathlib import Path

NB_PATH = Path(__file__).resolve().parents[1] / "Advanced_ML_Plus_Plus.ipynb"

FORBIDDEN_CV_TOKENS = (
    "cross_val_score",
    "cross_validate",
    "KFold",
    "StratifiedKFold",
    "GridSearchCV",
    "RandomizedSearchCV",
    "CalibratedClassifierCV",
)

FORBIDDEN_SEPARATION_TOKENS = (
    "standard-ml",
    "coe305_ann_svm_cnn",
)


def _load_notebook() -> dict:
    assert NB_PATH.exists(), f"Notebook missing at {NB_PATH}"
    return json.loads(NB_PATH.read_text(encoding="utf-8"))


def test_notebook_json_and_nbformat_structure():
    nb = _load_notebook()
    assert nb.get("nbformat") == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 10
    for cell in nb["cells"]:
        assert cell.get("cell_type") in {"markdown", "code"}
        assert isinstance(cell.get("source"), list)


def test_prespecified_design_appears_before_first_code_cell():
    nb = _load_notebook()
    first_cell = nb["cells"][0]
    assert first_cell["cell_type"] == "markdown"
    text = "".join(first_cell["source"]).lower()
    assert "pre-specified experimental design" in text
    assert "no-cross-validation" in text or "no cross-validation" in text


def test_all_code_cells_parse_and_obey_no_cv_and_separation_rules():
    nb = _load_notebook()
    code_cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    assert len(code_cells) >= 6

    for idx, cell in enumerate(code_cells):
        src = "".join(cell["source"])
        # Verify valid Python syntax
        ast.parse(src, filename=f"cell_{idx}")

        # Verify no cross-validation utilities are used anywhere
        for token in FORBIDDEN_CV_TOKENS:
            assert token not in src, f"Forbidden CV token '{token}' found in code cell {idx}"

        # Verify strict separation from deliverable 1 / older folder
        for token in FORBIDDEN_SEPARATION_TOKENS:
            assert token not in src, f"Forbidden separation token '{token}' found in code cell {idx}"


def test_report_md_and_pdf_have_no_repo_links_and_valid_pdf_header():
    root = NB_PATH.parent
    report_md = (root / "REPORT.md").read_text(encoding="utf-8").lower()
    assert "github.com" not in report_md
    assert "colab.research.google.com" not in report_md
    assert "pending standard-ml" not in report_md

    report_pdf = root / "REPORT.pdf"
    assert report_pdf.exists() and report_pdf.stat().st_size > 10_000
    assert report_pdf.read_bytes()[:5] == b"%PDF-"
