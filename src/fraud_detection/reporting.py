from importlib.metadata import version
import os
import platform
from pathlib import Path
import subprocess

import pandas as pd


PUBLISHED_RESULTS_COLUMNS = [
    "source_name",
    "citation",
    "source_url",
    "dataset_name",
    "model_name",
    "metric_name",
    "metric_value",
    "notes",
]


def validate_published_results_table(results: pd.DataFrame) -> pd.DataFrame:
    missing_columns = [column for column in PUBLISHED_RESULTS_COLUMNS if column not in results.columns]
    if missing_columns:
        missing_list = ", ".join(missing_columns)
        raise ValueError(f"Published results table is missing required columns: {missing_list}")
    return results.loc[:, PUBLISHED_RESULTS_COLUMNS].copy()


def load_published_results_table(path: Path) -> pd.DataFrame:
    results = pd.read_csv(path)
    return validate_published_results_table(results)


def capture_environment_details() -> dict[str, object]:
    packages = ["pandas", "scikit-learn", "imbalanced-learn", "xgboost", "lightgbm", "matplotlib", "seaborn"]
    package_versions = {package: version(package) for package in packages}
    gpu = {
        "available": False,
        "name": None,
    }
    try:
        result = subprocess.run(
            [
                "nvidia-smi",
                "--query-gpu=name",
                "--format=csv,noheader",
            ],
            capture_output=True,
            text=True,
            check=True,
        )
        gpu_names = [line.strip() for line in result.stdout.splitlines() if line.strip()]
        if gpu_names:
            gpu["available"] = True
            gpu["name"] = gpu_names[0]
    except Exception:
        pass

    return {
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or platform.machine(),
        "cpu_count": os.cpu_count() or 1,
        "gpu": gpu,
        "package_versions": package_versions,
    }


def get_modeling_output_paths(project_root: Path, stem: str) -> tuple[Path, Path]:
    output_dir = project_root / "figures" / "modeling"
    output_dir.mkdir(parents=True, exist_ok=True)
    return output_dir / f"{stem}.png", output_dir / f"{stem}.csv"


def export_table(dataframe: pd.DataFrame, path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    dataframe.to_csv(path, index=False)
    return path


def load_exported_table(path: Path) -> pd.DataFrame:
    return pd.read_csv(path)
