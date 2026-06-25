from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.feature_selection import RFECV
from sklearn.metrics import average_precision_score, classification_report, roc_auc_score
from sklearn.model_selection import learning_curve
from sklearn.pipeline import Pipeline

from .evaluation import get_score_and_pred_once
from .reporting import model_output_dir


def _preprocessing_pipeline(best_estimator) -> Pipeline:
    steps = []
    for name, step in best_estimator.steps:
        if name == "model":
            break
        if name == "under_sampling":
            continue
        steps.append((name, clone(step)))
    return Pipeline(steps)


def _final_model(best_estimator):
    return clone(best_estimator.named_steps["model"])


def _feature_names(pre_pipe: Pipeline, X_trans) -> np.ndarray:
    try:
        names = pre_pipe.named_steps["preprocess"].get_feature_names_out()
    except Exception:
        names = [f"feature_{index}" for index in range(X_trans.shape[1])]
    names = np.asarray(names)
    if len(names) != X_trans.shape[1]:
        names = np.asarray([f"feature_{index}" for index in range(X_trans.shape[1])])
    return names


def run_rfecv_for_result(
    name: str,
    result: dict,
    X_train,
    y_train,
    X_test,
    y_test,
    output_dir: Path,
    cv,
    threshold: float | None,
    n_jobs: int,
) -> dict | None:
    if not isinstance(result.get("model"), Pipeline):
        return None

    pre_pipe = _preprocessing_pipeline(result["model"])
    final_model = _final_model(result["model"])

    X_train_transformed = pre_pipe.fit_transform(X_train, y_train)
    X_test_transformed = pre_pipe.transform(X_test)
    feature_names = _feature_names(pre_pipe, X_train_transformed)

    rfecv = RFECV(
        estimator=final_model,
        step=2,
        min_features_to_select=6,
        cv=cv,
        scoring="average_precision",
        n_jobs=n_jobs,
    )

    try:
        rfecv.fit(X_train_transformed, y_train)
    except Exception as exc:
        return {
            "model": name,
            "status": "skipped",
            "reason": str(exc),
        }

    y_pred, y_score, score_type = get_score_and_pred_once(rfecv, X_test_transformed)
    if threshold is not None:
        y_pred = (y_score >= threshold).astype(int)

    report_df = pd.DataFrame(
        classification_report(y_test, y_pred, output_dict=True, zero_division=0)
    ).transpose()
    features = pd.DataFrame({
        "feature": feature_names,
        "selected": rfecv.support_,
        "ranking": rfecv.ranking_,
    })
    summary = {
        "model": name,
        "status": "ok",
        "score_type": score_type,
        "n_features_initial": X_train_transformed.shape[1],
        "n_features_selected": rfecv.n_features_,
        "pr_auc_original": result["summary"]["pr_auc"],
        "pr_auc_rfecv": average_precision_score(y_test, y_score),
        "roc_auc_original": result["summary"]["roc_auc"],
        "roc_auc_rfecv": roc_auc_score(y_test, y_score),
        "threshold": threshold,
    }

    folder = model_output_dir(output_dir, name)
    features.to_csv(folder / "rfecv_features.csv", index=False, encoding="utf-8-sig")
    report_df.to_csv(folder / "rfecv_classification_report.csv", index=True, encoding="utf-8-sig")
    pd.DataFrame([summary]).to_csv(folder / "rfecv_summary.csv", index=False, encoding="utf-8-sig")

    return summary


def run_learning_curve_for_result(
    name: str,
    result: dict,
    X_train,
    y_train,
    output_dir: Path,
    cv,
    n_jobs: int,
) -> pd.DataFrame | None:
    if not isinstance(result.get("model"), Pipeline):
        return None

    train_sizes, train_scores, validation_scores = learning_curve(
        estimator=result["model"],
        X=X_train,
        y=y_train,
        train_sizes=np.linspace(0.2, 1.0, 8),
        cv=cv,
        scoring="average_precision",
        n_jobs=n_jobs,
        shuffle=True,
        random_state=42,
    )

    curve = pd.DataFrame({
        "train_size": train_sizes,
        "train_mean_ap": train_scores.mean(axis=1),
        "train_std_ap": train_scores.std(axis=1),
        "validation_mean_ap": validation_scores.mean(axis=1),
        "validation_std_ap": validation_scores.std(axis=1),
    })
    curve["gap_train_validation"] = curve["train_mean_ap"] - curve["validation_mean_ap"]

    folder = model_output_dir(output_dir, name)
    curve.to_csv(folder / "learning_curve.csv", index=False, encoding="utf-8-sig")

    plt.figure(figsize=(8, 5))
    plt.plot(curve["train_size"], curve["train_mean_ap"], marker="o", label="Train AP")
    plt.plot(curve["train_size"], curve["validation_mean_ap"], marker="o", label="Validation AP")
    plt.fill_between(
        curve["train_size"],
        curve["train_mean_ap"] - curve["train_std_ap"],
        curve["train_mean_ap"] + curve["train_std_ap"],
        alpha=0.2,
    )
    plt.fill_between(
        curve["train_size"],
        curve["validation_mean_ap"] - curve["validation_std_ap"],
        curve["validation_mean_ap"] + curve["validation_std_ap"],
        alpha=0.2,
    )
    plt.xlabel("Nombre d'observations d'entrainement")
    plt.ylabel("Average Precision")
    plt.title(f"Learning curve - {name}")
    plt.legend()
    plt.tight_layout()
    plt.savefig(folder / "learning_curve.png", dpi=150)
    plt.close()

    return curve
