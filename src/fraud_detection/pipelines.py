from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import RobustScaler


RANDOM_STATE = 44


def get_cv_splitter() -> StratifiedKFold:
    return StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)


def build_preprocessor() -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            ("scale_time_amount", RobustScaler(), ["Time", "Amount"]),
        ],
        remainder="passthrough",
    )


def build_training_pipeline(estimator, use_smote: bool = False) -> ImbPipeline:
    steps = [("preprocess", build_preprocessor())]
    if use_smote:
        steps.append(("smote", SMOTE(random_state=RANDOM_STATE)))
    steps.append(("model", estimator))
    return ImbPipeline(steps=steps)
