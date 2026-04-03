import json
from pathlib import Path


ACTIVE_NOTEBOOKS = [
    "01_business_understanding.ipynb",
    "02_data_understanding.ipynb",
    "03_data_preparation.ipynb",
    "04_modeling_and_evaluation.ipynb",
]


def _read_notebook_source(notebook_path: Path) -> str:
    notebook = json.loads(notebook_path.read_text(encoding="utf-8"))
    return "\n".join(
        "".join(cell.get("source", []))
        for cell in notebook.get("cells", [])
        if cell.get("cell_type") in {"code", "markdown"}
    )


def test_active_notebooks_exist_in_expected_order(project_root):
    notebooks_dir = project_root / "notebooks"

    notebook_names = [path.name for path in sorted(notebooks_dir.glob("[0-9][0-9]_*.ipynb"))]

    assert notebook_names == ACTIVE_NOTEBOOKS


def test_active_notebooks_do_not_contain_absolute_machine_paths(project_root):
    notebooks_dir = project_root / "notebooks"

    forbidden_tokens = [
        "C:\\\\",
        "C:/",
        "OneDrive",
        "Desktop",
        "/Users/",
        "\\Users\\",
    ]

    for notebook_name in ACTIVE_NOTEBOOKS:
        notebook_path = notebooks_dir / notebook_name
        combined_source = _read_notebook_source(notebook_path)

        assert not any(token in combined_source for token in forbidden_tokens), notebook_name


def test_notebooks_include_required_assignment_sections(project_root):
    notebooks_dir = project_root / "notebooks"

    expected_phrases = {
        "01_business_understanding.ipynb": [
            "Business Understanding",
            "success criteria",
            "public dataset",
        ],
        "02_data_understanding.ipynb": [
            "Data Understanding",
            "imbalance",
            "descriptive",
        ],
        "03_data_preparation.ipynb": [
            "Data Preparation",
            "preprocessing",
            "cross-validation",
        ],
        "04_modeling_and_evaluation.ipynb": [
            "Modeling",
            "5-fold",
            "mean/std",
            "environment",
            "timing",
            "progress",
        ],
    }

    for notebook_name, phrases in expected_phrases.items():
        source = _read_notebook_source(notebooks_dir / notebook_name)
        for phrase in phrases:
            assert phrase in source, f"{phrase!r} missing from {notebook_name}"


def test_active_notebooks_import_reusable_project_helpers(project_root):
    notebooks_dir = project_root / "notebooks"

    for notebook_name in ACTIVE_NOTEBOOKS:
        source = _read_notebook_source(notebooks_dir / notebook_name)
        assert "from fraud_detection" in source, notebook_name


def test_modeling_notebook_uses_cached_results_and_progress(project_root):
    notebooks_dir = project_root / "notebooks"
    modeling_source = _read_notebook_source(notebooks_dir / "04_modeling_and_evaluation.ipynb")

    assert "export_table" in modeling_source
    assert "get_modeling_output_paths" in modeling_source
    assert "run_or_load_model_experiments" in modeling_source
    assert "show_progress=True" in modeling_source


def test_modeling_notebook_includes_result_visualizations(project_root):
    notebooks_dir = project_root / "notebooks"
    modeling_source = _read_notebook_source(notebooks_dir / "04_modeling_and_evaluation.ipynb")

    required_phrases = [
        "confusion matrix",
        "ROC curve",
        "Precision-Recall",
        "timing",
        "f1_mean",
        "roc_curve",
        "precision_recall_curve",
    ]

    for phrase in required_phrases:
        assert phrase in modeling_source


def test_modeling_notebook_auto_exports_result_figures(project_root):
    notebooks_dir = project_root / "notebooks"
    modeling_source = _read_notebook_source(notebooks_dir / "04_modeling_and_evaluation.ipynb")

    assert "plt.savefig" in modeling_source
    assert "get_modeling_output_paths" in modeling_source
    assert "model_f1_comparison" in modeling_source
    assert "best_model_confusion_matrix" in modeling_source
    assert "model_roc_pr_curves" in modeling_source


def test_presentation_outline_only_covers_steps_one_through_five(project_root):
    assert not (project_root / "presentation_outline.md").exists()


def test_step_six_and_seven_artifacts_are_removed(project_root):
    assert not (project_root / "notebooks" / "05_presentation_figures.ipynb").exists()
    assert not (project_root / "data" / "external" / "rapidminer_results_template.csv").exists()
