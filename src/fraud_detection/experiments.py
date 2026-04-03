from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path
import pickle
from time import perf_counter

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import get_scorer_names
from sklearn.model_selection import GridSearchCV, cross_val_predict
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from fraud_detection.pipelines import RANDOM_STATE, build_training_pipeline, get_cv_splitter


@dataclass(frozen=True)
class ModelConfig:
    name: str
    model_type: str
    algorithm: str
    estimator: object
    param_grid: dict[str, list]
    tuning_strategy: str = "GridSearchCV"
    use_smote: bool = False


SCORING = {
    "precision": "precision",
    "recall": "recall",
    "f1": "f1",
    "roc_auc": "roc_auc",
    "average_precision": "average_precision",
}


try:
    from tqdm.auto import tqdm
except Exception:  # pragma: no cover - fallback when tqdm is unavailable
    tqdm = None


def get_model_registry() -> OrderedDict[str, ModelConfig]:
    return OrderedDict(
        [
            (
                "Logistic Regression",
                ModelConfig(
                    name="Logistic Regression",
                    model_type="individual",
                    algorithm="LogisticRegression",
                    estimator=LogisticRegression(
                        random_state=RANDOM_STATE,
                        max_iter=600,
                        solver="liblinear",
                    ),
                    param_grid={
                        "model__C": [0.5, 1.0],
                        "model__class_weight": [None, "balanced"],
                    },
                    use_smote=True,
                ),
            ),
            (
                "Decision Tree",
                ModelConfig(
                    name="Decision Tree",
                    model_type="individual",
                    algorithm="DecisionTreeClassifier",
                    estimator=DecisionTreeClassifier(random_state=RANDOM_STATE),
                    param_grid={
                        "model__max_depth": [3, 5],
                        "model__min_samples_leaf": [1, 2],
                    },
                    use_smote=True,
                ),
            ),
            (
                "Random Forest",
                ModelConfig(
                    name="Random Forest",
                    model_type="ensemble",
                    algorithm="RandomForestClassifier",
                    estimator=RandomForestClassifier(
                        random_state=RANDOM_STATE,
                        n_jobs=1,
                    ),
                    param_grid={
                        "model__n_estimators": [50, 100],
                        "model__max_depth": [None, 6],
                    },
                    use_smote=False,
                ),
            ),
            (
                "XGBoost",
                ModelConfig(
                    name="XGBoost",
                    model_type="ensemble",
                    algorithm="XGBClassifier",
                    estimator=XGBClassifier(
                        device="cuda",
                        random_state=RANDOM_STATE,
                        eval_metric="logloss",
                        n_estimators=50,
                        max_depth=3,
                        learning_rate=0.1,
                        subsample=1.0,
                        colsample_bytree=1.0,
                        tree_method="hist",
                        n_jobs=1,
                        verbosity=0,
                    ),
                    param_grid={
                        "model__n_estimators": [50, 100],
                        "model__max_depth": [3, 5],
                    },
                    use_smote=False,
                ),
            ),
        ]
    )


def _build_search(config: ModelConfig) -> GridSearchCV:
    pipeline = build_training_pipeline(config.estimator, use_smote=config.use_smote)
    return GridSearchCV(
        estimator=pipeline,
        param_grid=config.param_grid,
        scoring=SCORING,
        cv=get_cv_splitter(),
        n_jobs=-1,
        refit="f1",
    )


def _summarize_search_results(search: GridSearchCV) -> dict[str, float]:
    summary = {}
    best_index = search.best_index_
    for metric_name in SCORING:
        summary[f"{metric_name}_mean"] = float(search.cv_results_[f"mean_test_{metric_name}"][best_index])
        summary[f"{metric_name}_std"] = float(search.cv_results_[f"std_test_{metric_name}"][best_index])
    return summary


def run_model_experiments(
    features: pd.DataFrame,
    target: pd.Series,
    show_progress: bool = False,
) -> dict[str, object]:
    available_scorers = get_scorer_names()
    missing_scorers = [metric for metric in SCORING.values() if metric not in available_scorers]
    if missing_scorers:
        missing_list = ", ".join(missing_scorers)
        raise ValueError(f"Missing scorers in sklearn installation: {missing_list}")

    rows = []
    best_f1 = float("-inf")
    best_model_name = None
    best_estimators = {}

    registry_items = list(get_model_registry().items())
    iterator = registry_items
    progress_bar = None
    if show_progress and tqdm is not None:
        progress_bar = tqdm(registry_items, desc="Training models", unit="model")
        iterator = progress_bar
    elif show_progress:
        print(f"Training {len(registry_items)} models...")

    for model_name, config in iterator:
        if progress_bar is not None:
            progress_bar.set_postfix(model=model_name)
        elif show_progress:
            print(f"Fitting {model_name}...")
        search = _build_search(config)

        start = perf_counter()
        search.fit(features, target)
        fit_time_seconds = perf_counter() - start

        current_best_estimator = search.best_estimator_
        score_summary = _summarize_search_results(search)

        row = {
            "model_name": model_name,
            "algorithm": config.algorithm,
            "model_type": config.model_type,
            "tuning_strategy": config.tuning_strategy,
            "best_params": search.best_params_,
            "fit_time_seconds": fit_time_seconds,
        }
        row.update(score_summary)
        rows.append(row)
        best_estimators[model_name] = current_best_estimator

        if row["f1_mean"] > best_f1:
            best_f1 = row["f1_mean"]
            best_model_name = model_name

    summary = pd.DataFrame(rows)
    model_artifacts = OrderedDict()
    if show_progress:
        print("Generating out-of-fold predictions for model visualizations...")
    for model_name, estimator in best_estimators.items():
        if show_progress:
            print(f"Scoring {model_name}...")
        y_score = cross_val_predict(
            estimator=estimator,
            X=features,
            y=target,
            cv=get_cv_splitter(),
            method="predict_proba",
            n_jobs=-1,
        )[:, 1]
        model_artifacts[model_name] = {
            "model_name": model_name,
            "y_true": target.to_numpy(),
            "y_pred": (y_score >= 0.5).astype(int),
            "y_score": y_score,
        }
    best_model_artifact = model_artifacts[best_model_name]
    return {
        "summary": summary,
        "model_artifacts": model_artifacts,
        "best_model": best_model_artifact,
    }


def run_or_load_model_experiments(
    features: pd.DataFrame,
    target: pd.Series,
    cache_path: Path,
    refresh: bool = False,
    show_progress: bool = False,
) -> dict[str, object]:
    cache_path = Path(cache_path)
    if cache_path.exists() and not refresh:
        if show_progress:
            print(f"Loading cached model results from {cache_path}")
        with cache_path.open("rb") as cache_file:
            cached_results = pickle.load(cache_file)
        required_keys = {"summary", "best_model", "model_artifacts"}
        if required_keys.issubset(cached_results):
            return cached_results
        if show_progress:
            print("Legacy cache format detected. Rebuilding cache...")

    if show_progress:
        print("Cache miss or refresh requested. Running model experiments...")
    results = run_model_experiments(features, target, show_progress=show_progress)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    with cache_path.open("wb") as cache_file:
        pickle.dump(results, cache_file)
    return results
