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
    "probability=True",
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
    assert (
        "no-cross-validation" in text
        or "no cross-validation" in text
        or "zero cross-validation" in text
    )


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


def test_notebook_execution_counts_outputs_and_required_sections():
    nb = _load_notebook()
    cells = nb["cells"]
    # No empty trailing cell
    assert "".join(cells[-1]["source"]).strip() != ""

    # Author name, ID, and Section 3 in title cell (zero placeholders remaining)
    title_md = "".join(cells[0]["source"])
    assert "Mohamed bendardf" in title_md
    assert "229912053" in title_md
    assert "**Section:** `3`" in title_md
    assert "Abdalraouf Alkabir" not in title_md
    assert "2309015482" not in title_md
    assert "[INSERT_ACTUAL_SECTION_BEFORE_EXPORT]" not in title_md
    assert "[Full Name]" not in title_md
    assert "[Student ID]" not in title_md
    assert "[Section]" not in title_md

    # Sequential execution counts 1..N, non-empty outputs, zero error outputs
    code_cells = [c for c in cells if c["cell_type"] == "code"]
    counts = [c.get("execution_count") for c in code_cells]
    assert counts == list(range(1, len(code_cells) + 1)), f"Non-sequential counts: {counts}"
    for idx, c in enumerate(code_cells, start=1):
        outs = c.get("outputs", [])
        assert len(outs) > 0, f"Code cell {idx} has no embedded output"
        err_outs = [o for o in outs if o.get("output_type") == "error"]
        assert len(err_outs) == 0, f"Code cell {idx} contains error output"

    # Required sections present across markdown cells
    all_md = "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "markdown").lower()
    for heading in ("task 1", "task 2", "task 3", "references"):
        assert heading in all_md, f"Missing required section '{heading}' in notebook"


def test_report_md_and_pdf_have_no_repo_links_and_valid_pdf_header():
    root = NB_PATH.parent
    report_md_raw = (root / "REPORT.md").read_text(encoding="utf-8")
    assert "Mohamed bendardf" in report_md_raw
    assert "229912053" in report_md_raw
    assert "**Section:** `3`" in report_md_raw
    assert "Abdalraouf Alkabir" not in report_md_raw
    assert "2309015482" not in report_md_raw
    assert "[INSERT_ACTUAL_SECTION_BEFORE_EXPORT]" not in report_md_raw
    assert "[Full Name]" not in report_md_raw
    assert "[Student ID]" not in report_md_raw
    assert "[Section]" not in report_md_raw

    report_md = report_md_raw.lower()
    assert "github.com" not in report_md
    assert "colab.research.google.com" not in report_md
    assert "http://" not in report_md
    assert "https://" not in report_md
    assert "pending standard-ml" not in report_md

    report_pdf = root / "REPORT.pdf"
    assert report_pdf.exists() and report_pdf.stat().st_size > 10_000
    assert report_pdf.read_bytes()[:5] == b"%PDF-"
