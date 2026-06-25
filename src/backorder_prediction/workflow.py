from __future__ import annotations

from time import perf_counter

import numpy as np
import pandas as pd
from imblearn.ensemble import BalancedBaggingClassifier
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    precision_recall_fscore_support,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from .config import RunConfig
from .data import prepare_dataset
from .diagnostics import run_learning_curve_for_result, run_rfecv_for_result
from .evaluation import (
    evaluate_fitted_search,
    make_pr_table,
    operating_point_summary,
)
from .features import ResidualFeatureEngineer, build_model_columns, build_residual_pairs
from .models import MODEL_SPECS, build_searches, validate_model_keys
from .reporting import (
    export_model_results,
    export_operating_points,
    export_predictions,
    export_summary,
)


CASCADE_NAME = "Cascade DecisionTree -> BalancedRandomForest"


def run_cascade_model(
    stage1_model,
    X_train,
    y_train,
    X_test,
    y_test,
    pairs: list[tuple[str, str]],
    numeric_columns: list[str],
    categorical_columns: list[str],
    random_state: int,
    n_jobs: int,
) -> dict:
    y_pred_stage1_train = stage1_model.predict(X_train)
    selected_train = y_pred_stage1_train == 1
    selected_train_index = np.flatnonzero(selected_train)

    if selected_train.sum() == 0:
        raise ValueError("Cascade impossible: le stage 1 ne retient aucun exemple train.")

    X_train_stage2 = X_train.iloc[selected_train_index].copy()
    y_train_stage2 = y_train.iloc[selected_train_index].copy()

    add_stage1_score = hasattr(stage1_model, "predict_proba")
    if add_stage1_score:
        stage1_train_score = stage1_model.predict_proba(X_train)[:, 1]
        X_train_stage2["score_stage1"] = stage1_train_score[selected_train_index]

    if y_train_stage2.nunique() < 2:
        raise ValueError("Cascade impossible: la zone retenue ne contient qu'une seule classe.")

    stage2_counts = y_train_stage2.value_counts()
    stage2_ratio = float(stage2_counts.min() / stage2_counts.max())
    stage2_sampling_strategy: float | str = 0.05 if stage2_ratio < 0.05 else "auto"

    stage2_numeric_columns = list(dict.fromkeys(numeric_columns + (["score_stage1"] if add_stage1_score else [])))
    stage2_preprocessor = ColumnTransformer(
        transformers=[
            (
                "all_features",
                SimpleImputer(strategy="most_frequent"),
                stage2_numeric_columns + categorical_columns,
            )
        ],
        remainder="drop",
    )
    stage2_model = BalancedBaggingClassifier(
        n_estimators=30,
        estimator=DecisionTreeClassifier(
            class_weight={0: 1, 1: 3},
            criterion="entropy",
            max_depth=None,
            min_samples_leaf=50,
            min_samples_split=150,
            splitter="best",
            random_state=random_state,
        ),
        max_samples=1.0,
        sampling_strategy=stage2_sampling_strategy,
        random_state=random_state,
        max_features=1.0,
        bootstrap=True,
        bootstrap_features=False,
        n_jobs=n_jobs,
    )
    pipe_stage2 = Pipeline([
        ("feature_engineering", ResidualFeatureEngineer(pairs=pairs)),
        ("preprocess", stage2_preprocessor),
        ("model", stage2_model),
    ])
    pipe_stage2.fit(X_train_stage2, y_train_stage2)

    y_pred_stage1_test = stage1_model.predict(X_test)
    selected_test = y_pred_stage1_test == 1
    selected_test_index = np.flatnonzero(selected_test)

    y_pred_cascade = np.zeros(len(y_test), dtype=int)
    y_score_cascade = np.zeros(len(y_test), dtype=float)
    stage1_test_score = None

    if len(selected_test_index) > 0:
        X_test_stage2 = X_test.iloc[selected_test_index].copy()
        if add_stage1_score:
            stage1_test_score = stage1_model.predict_proba(X_test)[:, 1]
            X_test_stage2["score_stage1"] = stage1_test_score[selected_test_index]

        y_pred_stage2 = pipe_stage2.predict(X_test_stage2)
        y_pred_cascade[selected_test_index] = y_pred_stage2

        if hasattr(pipe_stage2, "predict_proba"):
            y_score_cascade[selected_test_index] = pipe_stage2.predict_proba(X_test_stage2)[:, 1]
        else:
            y_score_cascade[selected_test_index] = y_pred_stage2

    report_text = classification_report(y_test, y_pred_cascade, zero_division=0)
    report_df = pd.DataFrame(
        classification_report(y_test, y_pred_cascade, output_dict=True, zero_division=0)
    ).transpose()
    precision_1, recall_1, f1_1, support_1 = precision_recall_fscore_support(
        y_test,
        y_pred_cascade,
        labels=[1],
        zero_division=0,
    )

    if len(np.unique(y_score_cascade)) > 1:
        roc_auc = roc_auc_score(y_test, y_score_cascade)
        pr_auc = average_precision_score(y_test, y_score_cascade)
        pr_table = make_pr_table(y_test, y_score_cascade)
    else:
        roc_auc = np.nan
        pr_auc = np.nan
        pr_table = None

    prediction_df = pd.DataFrame({
        "Cascade_predict": y_pred_cascade,
        "Cascade_score": y_score_cascade,
        "Cascade_stage1_predict": y_pred_stage1_test,
        "Cascade_stage1_selected": selected_test.astype(int),
    })
    if stage1_test_score is not None:
        prediction_df["Cascade_stage1_score"] = stage1_test_score

    summary = {
        "model": CASCADE_NAME,
        "model_key": "cascade",
        "score_type": "cascade_predict",
        "best_cv_score": np.nan,
        "best_params": {
            "stage1_model": "DecisionTree",
            "stage2_model": "BalancedBaggingClassifier",
            "stage1_prediction": "predict",
            "stage2_prediction": "predict",
            "stage2_sampling_strategy": stage2_sampling_strategy,
        },
        "accuracy": accuracy_score(y_test, y_pred_cascade),
        "roc_auc": roc_auc,
        "pr_auc": pr_auc,
        "precision_1": precision_1[0],
        "recall_1": recall_1[0],
        "f1_1": f1_1[0],
        "support_1": support_1[0],
        "n_predicted_1": int(np.sum(y_pred_cascade == 1)),
        "stage1_n_alertes_test": int(selected_test.sum()),
    }

    return {
        "name": CASCADE_NAME,
        "model_key": "cascade",
        "grid": None,
        "model": {
            "stage1": stage1_model,
            "stage2": pipe_stage2,
        },
        "summary": summary,
        "report": report_text,
        "report_df": report_df,
        "pr_table": pr_table,
        "prediction_df": prediction_df,
        "test_score": y_score_cascade,
    }


def run_workflow(config: RunConfig) -> dict[str, dict]:
    model_keys = validate_model_keys(config.models)
    config.output_dir.mkdir(parents=True, exist_ok=True)

    dataset = prepare_dataset(
        data_dir=config.data_dir,
        target_column=config.target_column,
        sample_majority=config.sample_majority,
        sample_minority=config.sample_minority,
        random_state=config.random_state,
    )
    pairs = build_residual_pairs()
    numeric_columns, categorical_columns = build_model_columns(
        numeric_columns=dataset.numeric_columns,
        categorical_columns=dataset.categorical_columns,
        features=dataset.features,
        pairs=pairs,
    )

    X_train, X_test, y_train, y_test = train_test_split(
        dataset.X,
        dataset.y,
        test_size=config.test_size,
        stratify=dataset.y,
        random_state=config.random_state,
    )
    cv = StratifiedKFold(
        n_splits=config.cv_splits,
        shuffle=True,
        random_state=config.random_state,
    )
    searches = build_searches(
        pairs=pairs,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        cv=cv,
        random_state=config.random_state,
        n_iter=config.n_iter,
        n_jobs=config.n_jobs,
    )

    evaluations: dict[str, dict] = {}
    for model_key in model_keys:
        spec = MODEL_SPECS[model_key]
        grid = searches[model_key]
        print("=" * 80)
        print(f"Entrainement: {spec.name}")
        print("=" * 80)
        start = perf_counter()
        grid.fit(X_train, y_train)
        print(f"{spec.name}.fit: {perf_counter() - start:.2f} s")

        result = evaluate_fitted_search(
            spec=spec,
            grid=grid,
            X_test=X_test,
            y_test=y_test,
            make_pr_tables=config.make_pr_tables,
        )
        evaluations[result["name"]] = result
        print(result["report"])

    if config.run_cascade and "DecisionTree" in evaluations:
        print("=" * 80)
        print(CASCADE_NAME)
        print("=" * 80)
        cascade_result = run_cascade_model(
            stage1_model=evaluations["DecisionTree"]["model"],
            X_train=X_train,
            y_train=y_train,
            X_test=X_test,
            y_test=y_test,
            pairs=pairs,
            numeric_columns=numeric_columns,
            categorical_columns=categorical_columns,
            random_state=config.random_state,
            n_jobs=config.n_jobs,
        )
        evaluations[cascade_result["name"]] = cascade_result
        print(cascade_result["report"])

    summary = export_summary(config.output_dir, evaluations)
    if not summary.empty:
        printable = summary.drop(columns=["best_params"], errors="ignore")
        print("\nTABLEAU COMPARATIF")
        print(printable.to_string(index=False))

    operating_points = {
        name: operating_point_summary(y_test, result["test_score"])
        for name, result in evaluations.items()
    }

    if config.export_results:
        export_predictions(config.output_dir, y_test, evaluations)
        export_operating_points(config.output_dir, operating_points)
        for result in evaluations.values():
            export_model_results(config.output_dir, result)

    if config.run_rfecv:
        rfecv_rows = []
        for result in evaluations.values():
            spec = MODEL_SPECS.get(result["model_key"])
            threshold = spec.custom_threshold if spec is not None else None
            rfecv_summary = run_rfecv_for_result(
                name=result["name"],
                result=result,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                output_dir=config.output_dir,
                cv=cv,
                threshold=threshold,
                n_jobs=config.n_jobs,
            )
            if rfecv_summary is not None:
                rfecv_rows.append(rfecv_summary)
        if rfecv_rows:
            pd.DataFrame(rfecv_rows).to_csv(
                config.output_dir / "rfecv_summary.csv",
                index=False,
                encoding="utf-8-sig",
            )

    if config.run_learning_curves:
        for result in evaluations.values():
            run_learning_curve_for_result(
                name=result["name"],
                result=result,
                X_train=X_train,
                y_train=y_train,
                output_dir=config.output_dir,
                cv=cv,
                n_jobs=config.n_jobs,
            )

    return evaluations
