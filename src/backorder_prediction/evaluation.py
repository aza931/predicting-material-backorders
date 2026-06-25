from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
)

from .models import ModelSpec


def get_score_and_pred_once(model, X, pos_label: int = 1):
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(X)
        classes = np.asarray(model.classes_)
        positive_index = np.where(classes == pos_label)[0][0]
        y_score = probabilities[:, positive_index]
        y_pred = classes[np.argmax(probabilities, axis=1)]
        return y_pred, y_score, "predict_proba"

    if hasattr(model, "decision_function"):
        raw_score = model.decision_function(X)
        classes = np.asarray(model.classes_)
        if len(classes) != 2:
            raise ValueError("Cas multiclasses non gere.")
        y_pred = np.where(raw_score >= 0, classes[1], classes[0])
        y_score = raw_score if classes[1] == pos_label else -raw_score
        return y_pred, y_score, "decision_function"

    raise ValueError("Modele sans predict_proba ni decision_function.")


def extract_best_cv_scores(grid) -> dict[str, float]:
    results = pd.DataFrame(grid.cv_results_)
    best_idx = grid.best_index_
    score_columns = [col for col in results.columns if col.startswith("mean_test")]
    scores = {}
    for column in score_columns:
        clean_name = column.replace("mean_test_", "cv_")
        clean_name = clean_name.replace("mean_test_score", "cv_score")
        scores[clean_name] = results.loc[best_idx, column]
    return scores


def make_pr_table(y_true, y_score) -> pd.DataFrame:
    precision, recall, thresholds = precision_recall_curve(y_true, y_score)
    pr_table = pd.DataFrame({
        "threshold": thresholds,
        "precision": precision[:-1],
        "recall": recall[:-1],
    })
    pr_table["n_alertes"] = [int((y_score >= threshold).sum()) for threshold in pr_table["threshold"]]
    pr_table["f1"] = (
        2 * pr_table["precision"] * pr_table["recall"]
        / (pr_table["precision"] + pr_table["recall"])
    )
    return pr_table


def evaluate_fitted_search(spec: ModelSpec, grid, X_test, y_test, make_pr_tables: bool = True) -> dict:
    model = grid.best_estimator_
    y_pred, y_score, score_type = get_score_and_pred_once(model, X_test, pos_label=1)
    precision_1, recall_1, f1_1, support_1 = precision_recall_fscore_support(
        y_test,
        y_pred,
        labels=[1],
        zero_division=0,
    )

    summary = {
        "model": spec.name,
        "model_key": spec.key,
        "score_type": score_type,
        "best_cv_score": grid.best_score_,
        "best_params": grid.best_params_,
        "accuracy": accuracy_score(y_test, y_pred),
        "roc_auc": roc_auc_score(y_test, y_score),
        "pr_auc": average_precision_score(y_test, y_score),
        "precision_1": precision_1[0],
        "recall_1": recall_1[0],
        "f1_1": f1_1[0],
        "support_1": support_1[0],
        "n_predicted_1": int(np.sum(y_pred == 1)),
    }
    summary.update(extract_best_cv_scores(grid))

    report_text = classification_report(y_test, y_pred, zero_division=0)
    report_df = pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    ).transpose()

    prediction_df = pd.DataFrame({
        f"{spec.prediction_prefix}_predict": y_pred,
        f"{spec.prediction_prefix}_score": y_score,
    })

    return {
        "name": spec.name,
        "model_key": spec.key,
        "grid": grid,
        "model": model,
        "summary": summary,
        "report": report_text,
        "report_df": report_df,
        "pr_table": make_pr_table(y_test, y_score) if make_pr_tables else None,
        "prediction_df": prediction_df,
        "test_score": y_score,
    }


def best_precision_at_min_recall(y_true, y_score, min_recall: float = 0.50):
    pr_table = make_pr_table(y_true, y_score)
    candidates = pr_table[pr_table["recall"] >= min_recall]
    if candidates.empty:
        return None, pr_table
    return candidates.sort_values("precision", ascending=False).iloc[0], pr_table


def best_recall_at_min_precision(y_true, y_score, min_precision: float = 0.70):
    pr_table = make_pr_table(y_true, y_score)
    candidates = pr_table[pr_table["precision"] >= min_precision]
    if candidates.empty:
        return None, pr_table
    return candidates.sort_values("recall", ascending=False).iloc[0], pr_table


def operating_point_summary(
    y_true,
    y_score,
    recalls: tuple[float, ...] = (0.30, 0.50, 0.70),
    precisions: tuple[float, ...] = (0.20, 0.50, 0.70, 0.80),
) -> pd.DataFrame:
    rows = []
    for recall_target in recalls:
        best, _ = best_precision_at_min_recall(y_true, y_score, min_recall=recall_target)
        if best is not None:
            rows.append({
                "constraint": f"recall >= {recall_target}",
                "threshold": best["threshold"],
                "precision": best["precision"],
                "recall": best["recall"],
                "n_alertes": best["n_alertes"],
            })

    for precision_target in precisions:
        best, _ = best_recall_at_min_precision(y_true, y_score, min_precision=precision_target)
        if best is not None:
            rows.append({
                "constraint": f"precision >= {precision_target}",
                "threshold": best["threshold"],
                "precision": best["precision"],
                "recall": best["recall"],
                "n_alertes": best["n_alertes"],
            })

    return pd.DataFrame(rows)
