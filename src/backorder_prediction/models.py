from __future__ import annotations

from dataclasses import dataclass
from math import prod
from typing import Any

from imblearn.ensemble import BalancedBaggingClassifier
from imblearn.pipeline import Pipeline as ImbPipeline
from imblearn.under_sampling import RandomUnderSampler
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import precision_recall_curve
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .features import ResidualFeatureEngineer


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    prediction_prefix: str
    custom_threshold: float | None


MODEL_SPECS = {
    "decision_tree": ModelSpec(
        key="decision_tree",
        name="DecisionTree",
        prediction_prefix="DecisionTree",
        custom_threshold=0.75,
    ),
    "extra_trees": ModelSpec(
        key="extra_trees",
        name="ExtraTrees",
        prediction_prefix="ExtraTrees",
        custom_threshold=0.75,
    ),
    "random_forest": ModelSpec(
        key="random_forest",
        name="BalancedRandomForest",
        prediction_prefix="RandomForest",
        custom_threshold=0.75,
    ),
    "hist_gradient_boosting": ModelSpec(
        key="hist_gradient_boosting",
        name="HistGradientBoosting",
        prediction_prefix="HistGB",
        custom_threshold=0.75,
    ),
}


def validate_model_keys(model_keys: tuple[str, ...]) -> tuple[str, ...]:
    unknown = [key for key in model_keys if key not in MODEL_SPECS]
    if unknown:
        valid = ", ".join(sorted(MODEL_SPECS))
        raise ValueError(f"Modele inconnu: {unknown}. Modeles valides: {valid}")
    return model_keys


def make_tree_preprocessor(numeric_columns: list[str], categorical_columns: list[str]) -> ColumnTransformer:
    return ColumnTransformer(
        transformers=[
            (
                "all_features",
                SimpleImputer(strategy="most_frequent"),
                numeric_columns + categorical_columns,
            )
        ],
        remainder="drop",
    )


def make_feature_engineer(pairs: list[tuple[str, str]]) -> ResidualFeatureEngineer:
    return ResidualFeatureEngineer(
        pairs=pairs,
        learn_on_class=0,
        clip=False,
        abs_residual=True,
        add_business_features=True,
    )


def precision_at_min_recall_score(estimator, X, y, min_recall: float = 0.50) -> float:
    if hasattr(estimator, "predict_proba"):
        y_score = estimator.predict_proba(X)[:, 1]
    elif hasattr(estimator, "decision_function"):
        y_score = estimator.decision_function(X)
    else:
        raise ValueError("Estimateur sans predict_proba ni decision_function.")

    precision, recall, _ = precision_recall_curve(y, y_score)
    precision = precision[:-1]
    recall = recall[:-1]
    mask = recall >= min_recall
    if not mask.any():
        return 0.0
    return float(precision[mask].max())


def _count_parameter_combinations(param_grid: dict[str, list[Any]]) -> int:
    return prod(len(values) for values in param_grid.values())


def _randomized_n_iter(param_grid: dict[str, list[Any]], requested: int) -> int:
    return min(int(requested), _count_parameter_combinations(param_grid))


def build_searches(
    pairs: list[tuple[str, str]],
    numeric_columns: list[str],
    categorical_columns: list[str],
    cv,
    random_state: int,
    n_iter: int,
    n_jobs: int,
) -> dict[str, GridSearchCV | RandomizedSearchCV]:
    searches: dict[str, GridSearchCV | RandomizedSearchCV] = {}

    decision_tree = DecisionTreeClassifier(splitter="best", random_state=random_state)
    tree_pipeline = ImbPipeline([
        ("feature_engineering", make_feature_engineer(pairs)),
        ("preprocess", make_tree_preprocessor(numeric_columns, categorical_columns)),
        ("under_sampling", RandomUnderSampler(random_state=random_state)),
        ("model", decision_tree),
    ])
    tree_grid = {
        "under_sampling__sampling_strategy": [0.07],
        "model__class_weight": ["balanced"],
        "model__criterion": ["entropy"],
        "model__max_depth": [None],
        "model__min_samples_leaf": [100],
        "model__min_samples_split": [200],
    }
    searches["decision_tree"] = GridSearchCV(
        tree_pipeline,
        tree_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
    )

    extra_pipeline = ImbPipeline([
        ("feature_engineering", make_feature_engineer(pairs)),
        ("preprocess", make_tree_preprocessor(numeric_columns, categorical_columns)),
        ("under_sampling", RandomUnderSampler(random_state=random_state)),
        ("model", ExtraTreesClassifier(random_state=random_state, n_jobs=n_jobs)),
    ])
    extra_grid = {
        "under_sampling__sampling_strategy": [0.02, 0.05],
        "model__class_weight": [{0: 1, 1: 59}],
        "model__n_estimators": [100],
        "model__max_depth": [None],
        "model__min_samples_leaf": [0.0008, 0.0005],
        "model__min_samples_split": [150, 200],
        "model__max_features": [0.5, 0.8],
        "model__criterion": ["gini"],
    }
    searches["extra_trees"] = RandomizedSearchCV(
        extra_pipeline,
        param_distributions=extra_grid,
        n_iter=_randomized_n_iter(extra_grid, n_iter),
        scoring=lambda est, X, y: precision_at_min_recall_score(est, X, y, min_recall=0.50),
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
        random_state=random_state,
    )

    base_tree = DecisionTreeClassifier(splitter="best", random_state=random_state)
    rf_pipeline = Pipeline([
        ("feature_engineering", make_feature_engineer(pairs)),
        ("preprocess", make_tree_preprocessor(numeric_columns, categorical_columns)),
        (
            "model",
            BalancedBaggingClassifier(
                estimator=base_tree,
                max_samples=1.0,
                random_state=random_state,
                max_features=1.0,
                bootstrap_features=False,
                n_jobs=n_jobs,
            ),
        ),
    ])
    rf_grid = {
        "model__sampling_strategy": [0.05],
        "model__n_estimators": [30],
        "model__estimator__class_weight": [{0: 1, 1: 3}],
        "model__bootstrap": [True],
        "model__estimator__criterion": ["entropy"],
        "model__estimator__max_depth": [None],
        "model__estimator__min_samples_leaf": [100],
        "model__estimator__min_samples_split": [200],
    }
    searches["random_forest"] = GridSearchCV(
        rf_pipeline,
        rf_grid,
        scoring="average_precision",
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
    )

    hgb_pipeline = ImbPipeline([
        ("feature_engineering", make_feature_engineer(pairs)),
        ("preprocess", make_tree_preprocessor(numeric_columns, categorical_columns)),
        ("under_sampling", RandomUnderSampler(random_state=random_state)),
        (
            "model",
            HistGradientBoostingClassifier(
                loss="log_loss",
                random_state=random_state,
                early_stopping=True,
            ),
        ),
    ])
    hgb_grid = {
        "under_sampling__sampling_strategy": [0.02, 0.05, 0.10, 0.20],
        "model__class_weight": [{0: 1, 1: 60}],
        "model__learning_rate": [0.01, 0.005],
        "model__max_iter": [300],
        "model__max_leaf_nodes": [30, 60],
        "model__min_samples_leaf": [200, 100],
        "model__l2_regularization": [0.1, 0.01],
        "model__max_bins": [110],
    }
    searches["hist_gradient_boosting"] = RandomizedSearchCV(
        hgb_pipeline,
        param_distributions=hgb_grid,
        n_iter=_randomized_n_iter(hgb_grid, n_iter),
        scoring=lambda est, X, y: precision_at_min_recall_score(est, X, y, min_recall=0.50),
        cv=cv,
        n_jobs=n_jobs,
        verbose=1,
        random_state=random_state,
    )

    return searches
