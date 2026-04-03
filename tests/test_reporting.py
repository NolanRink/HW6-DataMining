from pathlib import Path

import pandas as pd
import pytest

from fraud_detection.reporting import (
    capture_environment_details,
    export_table,
    get_modeling_output_paths,
    load_exported_table,
    validate_published_results_table,
)


def test_validate_published_results_table_requires_source_and_citation_fields():
    published_results = pd.DataFrame(
        [
            {
                "source_name": "Example Paper",
                "citation": "Doe et al. (2024)",
                "source_url": "https://example.com/paper",
                "dataset_name": "creditcard.csv",
                "model_name": "Random Forest",
                "metric_name": "ROC-AUC",
                "metric_value": 0.98,
                "notes": "Benchmark result",
            }
        ]
    )

    validated = validate_published_results_table(published_results)

    assert list(validated.columns) == [
        "source_name",
        "citation",
        "source_url",
        "dataset_name",
        "model_name",
        "metric_name",
        "metric_value",
        "notes",
    ]


def test_validate_published_results_table_rejects_missing_required_columns():
    incomplete_results = pd.DataFrame(
        [
            {
                "source_name": "Example Paper",
                "dataset_name": "creditcard.csv",
                "model_name": "Random Forest",
                "metric_name": "ROC-AUC",
                "metric_value": 0.98,
            }
        ]
    )

    with pytest.raises(ValueError, match="citation"):
        validate_published_results_table(incomplete_results)


def test_capture_environment_details_returns_hardware_and_software_fields():
    environment = capture_environment_details()

    assert "python_version" in environment
    assert "platform" in environment
    assert "processor" in environment
    assert "cpu_count" in environment
    assert "gpu" in environment
    assert "package_versions" in environment
    assert environment["cpu_count"] >= 1
    assert "pandas" in environment["package_versions"]


def test_get_modeling_output_paths_creates_modeling_directory(project_root):
    figure_path, table_path = get_modeling_output_paths(project_root, "model_comparison")

    assert figure_path == project_root / "figures" / "modeling" / "model_comparison.png"
    assert table_path == project_root / "figures" / "modeling" / "model_comparison.csv"
    assert figure_path.parent.exists()


def test_export_table_and_load_exported_table_round_trip(tmp_path):
    table = pd.DataFrame([{"model_name": "XGBoost", "f1_mean": 0.92}])
    export_path = tmp_path / "summary.csv"

    export_table(table, export_path)
    loaded = load_exported_table(export_path)

    assert loaded.equals(table)
