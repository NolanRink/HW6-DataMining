import inspect

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler

from fraud_detection.pipelines import (
    RANDOM_STATE,
    build_preprocessor,
    build_training_pipeline,
    get_cv_splitter,
)


def test_get_cv_splitter_returns_five_fold_stratified_configuration():
    splitter = get_cv_splitter()

    assert isinstance(splitter, StratifiedKFold)
    assert splitter.n_splits == 5
    assert splitter.shuffle is True
    assert splitter.random_state == RANDOM_STATE


def test_build_preprocessor_scales_only_time_and_amount():
    preprocessor = build_preprocessor()

    assert isinstance(preprocessor, ColumnTransformer)
    assert preprocessor.remainder == "passthrough"

    transformer_name, transformer, columns = preprocessor.transformers[0]
    assert transformer_name == "scale_time_amount"
    assert isinstance(transformer, RobustScaler)
    assert columns == ["Time", "Amount"]


def test_build_training_pipeline_places_smote_inside_imblearn_pipeline():
    pipeline = build_training_pipeline(estimator=object(), use_smote=True)

    assert isinstance(pipeline, ImbPipeline)
    step_names = list(pipeline.named_steps)
    assert step_names == ["preprocess", "smote", "model"]
    assert isinstance(pipeline.named_steps["smote"], SMOTE)


def test_pipeline_module_does_not_reference_legacy_preprocessed_csv_workflow():
    import fraud_detection.pipelines as pipelines_module

    source = inspect.getsource(pipelines_module)

    assert "data/preprocessed" not in source
