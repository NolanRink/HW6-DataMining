from pathlib import Path

import pandas as pd


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_PATH = PROJECT_ROOT / "data" / "creditcard.csv"
TARGET_COLUMN = "Class"


def get_project_root() -> Path:
    return PROJECT_ROOT


def get_dataset_path() -> Path:
    return DATASET_PATH


def load_creditcard_data() -> pd.DataFrame:
    return pd.read_csv(get_dataset_path())


def get_feature_target_data() -> tuple[pd.DataFrame, pd.Series]:
    data = load_creditcard_data()
    features = data.drop(columns=[TARGET_COLUMN])
    target = data[TARGET_COLUMN].rename(TARGET_COLUMN)
    return features, target


def summarize_class_balance(target: pd.Series) -> dict[str, float | int]:
    counts = target.value_counts().sort_values(ascending=False)
    majority_class = int(counts.index[0])
    minority_class = int(counts.index[-1])
    majority_count = int(counts.iloc[0])
    minority_count = int(counts.iloc[-1])
    return {
        "majority_class": majority_class,
        "minority_class": minority_class,
        "majority_count": majority_count,
        "minority_count": minority_count,
        "fraud_rate": minority_count / int(target.shape[0]),
        "imbalance_ratio": majority_count / minority_count,
    }


def describe_feature_groups(features: pd.DataFrame) -> dict[str, list[str] | int]:
    pca_features = [column for column in features.columns if column.startswith("V")]
    scaled_features = [column for column in ["Time", "Amount"] if column in features.columns]
    return {
        "pca_features": pca_features,
        "scaled_features": scaled_features,
        "passthrough_features": pca_features,
        "feature_count": features.shape[1],
    }
