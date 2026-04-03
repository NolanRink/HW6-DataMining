import pandas as pd
from sklearn.datasets import make_classification

from fraud_detection.experiments import (
    get_model_registry,
    run_or_load_model_experiments,
    run_model_experiments,
)


def test_get_model_registry_contains_two_individual_and_two_ensemble_models():
    registry = get_model_registry()

    assert list(registry) == [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]
    model_types = [config.model_type for config in registry.values()]
    assert model_types.count("individual") == 2
    assert model_types.count("ensemble") == 2


def test_model_registry_exposes_algorithm_hyperparameters_and_tuning_strategy():
    registry = get_model_registry()

    for config in registry.values():
        assert isinstance(config.algorithm, str)
        assert isinstance(config.tuning_strategy, str)
        assert config.tuning_strategy == "GridSearchCV"
        assert len(config.param_grid) >= 2


def test_xgboost_model_is_configured_to_use_cuda():
    registry = get_model_registry()
    xgboost_config = registry["XGBoost"]

    assert xgboost_config.estimator.get_params()["device"] == "cuda"


def test_run_model_experiments_returns_mean_std_metrics_and_best_model_oof_predictions():
    feature_array, target_array = make_classification(
        n_samples=120,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.9, 0.1],
        random_state=44,
    )
    features = pd.DataFrame(feature_array, columns=[f"V{i}" for i in range(1, 7)] + ["Time", "Amount"])
    target = pd.Series(target_array, name="Class")

    results = run_model_experiments(features, target)

    summary = results["summary"]
    best_model = results["best_model"]
    model_artifacts = results["model_artifacts"]

    assert list(summary["model_name"]) == [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]
    for column in [
        "precision_mean",
        "precision_std",
        "recall_mean",
        "recall_std",
        "f1_mean",
        "f1_std",
        "roc_auc_mean",
        "roc_auc_std",
        "average_precision_mean",
        "average_precision_std",
        "fit_time_seconds",
    ]:
        assert column in summary.columns

    assert summary["fit_time_seconds"].gt(0).all()
    assert set(best_model) == {"model_name", "y_true", "y_pred", "y_score"}
    assert list(model_artifacts) == [
        "Logistic Regression",
        "Decision Tree",
        "Random Forest",
        "XGBoost",
    ]
    for artifact in model_artifacts.values():
        assert set(artifact) == {"model_name", "y_true", "y_pred", "y_score"}
        assert len(artifact["y_true"]) == len(target)
        assert len(artifact["y_pred"]) == len(target)
        assert len(artifact["y_score"]) == len(target)
    assert len(best_model["y_true"]) == len(target)
    assert len(best_model["y_pred"]) == len(target)
    assert len(best_model["y_score"]) == len(target)


def test_run_or_load_model_experiments_reuses_cached_results(tmp_path, monkeypatch):
    feature_array, target_array = make_classification(
        n_samples=80,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.9, 0.1],
        random_state=44,
    )
    features = pd.DataFrame(feature_array, columns=[f"V{i}" for i in range(1, 7)] + ["Time", "Amount"])
    target = pd.Series(target_array, name="Class")
    cache_path = tmp_path / "experiment_cache.pkl"

    called = {"count": 0}

    def fake_run_model_experiments(X, y, show_progress=False):
        called["count"] += 1
        return {
            "summary": pd.DataFrame([{"model_name": "Cached Model", "f1_mean": 0.9}]),
            "model_artifacts": {
                "Cached Model": {
                    "model_name": "Cached Model",
                    "y_true": y.to_numpy(),
                    "y_pred": y.to_numpy(),
                    "y_score": y.astype(float).to_numpy(),
                }
            },
            "best_model": {
                "model_name": "Cached Model",
                "y_true": y.to_numpy(),
                "y_pred": y.to_numpy(),
                "y_score": y.astype(float).to_numpy(),
            },
        }

    monkeypatch.setattr("fraud_detection.experiments.run_model_experiments", fake_run_model_experiments)

    first = run_or_load_model_experiments(features, target, cache_path, refresh=True, show_progress=True)
    second = run_or_load_model_experiments(features, target, cache_path, refresh=False, show_progress=True)

    assert called["count"] == 1
    assert cache_path.exists()
    assert list(first["summary"]["model_name"]) == ["Cached Model"]
    assert list(second["summary"]["model_name"]) == ["Cached Model"]


def test_run_or_load_model_experiments_rebuilds_legacy_cache_without_model_artifacts(tmp_path, monkeypatch):
    feature_array, target_array = make_classification(
        n_samples=80,
        n_features=8,
        n_informative=5,
        n_redundant=1,
        weights=[0.9, 0.1],
        random_state=44,
    )
    features = pd.DataFrame(feature_array, columns=[f"V{i}" for i in range(1, 7)] + ["Time", "Amount"])
    target = pd.Series(target_array, name="Class")
    cache_path = tmp_path / "legacy_cache.pkl"

    legacy_results = {
        "summary": pd.DataFrame([{"model_name": "Legacy Model", "f1_mean": 0.8}]),
        "best_model": {
            "model_name": "Legacy Model",
            "y_true": target.to_numpy(),
            "y_pred": target.to_numpy(),
            "y_score": target.astype(float).to_numpy(),
        },
    }

    import pickle

    with cache_path.open("wb") as cache_file:
        pickle.dump(legacy_results, cache_file)

    called = {"count": 0}

    def fake_run_model_experiments(X, y, show_progress=False):
        called["count"] += 1
        return {
            "summary": pd.DataFrame([{"model_name": "Rebuilt Model", "f1_mean": 0.9}]),
            "model_artifacts": {
                "Rebuilt Model": {
                    "model_name": "Rebuilt Model",
                    "y_true": y.to_numpy(),
                    "y_pred": y.to_numpy(),
                    "y_score": y.astype(float).to_numpy(),
                }
            },
            "best_model": {
                "model_name": "Rebuilt Model",
                "y_true": y.to_numpy(),
                "y_pred": y.to_numpy(),
                "y_score": y.astype(float).to_numpy(),
            },
        }

    monkeypatch.setattr("fraud_detection.experiments.run_model_experiments", fake_run_model_experiments)

    rebuilt = run_or_load_model_experiments(features, target, cache_path, refresh=False, show_progress=False)

    assert called["count"] == 1
    assert list(rebuilt["summary"]["model_name"]) == ["Rebuilt Model"]
    assert "model_artifacts" in rebuilt
