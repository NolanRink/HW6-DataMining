from fraud_detection.data import (
    describe_feature_groups,
    get_dataset_path,
    get_feature_target_data,
    summarize_class_balance,
)


def test_get_dataset_path_uses_relative_project_data_location(project_root):
    dataset_path = get_dataset_path()

    assert dataset_path == project_root / "data" / "creditcard.csv"
    assert dataset_path.exists()


def test_get_feature_target_data_returns_expected_schema():
    features, target = get_feature_target_data()

    assert "Class" not in features.columns
    assert target.name == "Class"
    assert "Amount" in features.columns
    assert "Time" in features.columns
    assert len(features) == len(target)


def test_summarize_class_balance_reports_expected_fields():
    _, target = get_feature_target_data()

    summary = summarize_class_balance(target)

    assert set(summary) == {
        "majority_class",
        "minority_class",
        "majority_count",
        "minority_count",
        "fraud_rate",
        "imbalance_ratio",
    }
    assert summary["majority_count"] > summary["minority_count"] > 0
    assert 0 < summary["fraud_rate"] < 1
    assert summary["imbalance_ratio"] > 1


def test_describe_feature_groups_identifies_pca_and_numeric_fields():
    features, _ = get_feature_target_data()

    groups = describe_feature_groups(features)

    assert groups["pca_features"][0] == "V1"
    assert groups["pca_features"][-1] == "V28"
    assert groups["passthrough_features"] == groups["pca_features"]
    assert groups["scaled_features"] == ["Time", "Amount"]
    assert groups["feature_count"] == features.shape[1]
