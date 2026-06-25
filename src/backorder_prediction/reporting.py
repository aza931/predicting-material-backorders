from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd


def clean_folder_name(name: str) -> str:
    return re.sub(r'[<>:"/\\|?*]', "_", str(name)).strip()


def model_output_dir(output_dir: Path, model_name: str) -> Path:
    folder = output_dir / clean_folder_name(model_name)
    folder.mkdir(parents=True, exist_ok=True)
    return folder


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def export_model_results(output_dir: Path, result: dict) -> None:
    folder = model_output_dir(output_dir, result["name"])

    if result.get("pr_table") is not None:
        result["pr_table"].to_csv(
            folder / "precision_recall_curve.csv",
            index=False,
            encoding="utf-8-sig",
        )

    result["report_df"].to_csv(
        folder / "classification_report_default_threshold.csv",
        index=True,
        encoding="utf-8-sig",
    )

    summary = pd.DataFrame([result["summary"]]).copy()
    if "best_params" in summary.columns:
        summary["best_params"] = summary["best_params"].apply(
            lambda value: json.dumps(value, ensure_ascii=True, default=json_default)
        )
    summary.to_csv(folder / "summary_model.csv", index=False, encoding="utf-8-sig")


def export_summary(output_dir: Path, evaluations: dict[str, dict]) -> pd.DataFrame:
    output_dir.mkdir(parents=True, exist_ok=True)
    summary = pd.DataFrame([result["summary"] for result in evaluations.values()])
    if not summary.empty:
        summary_for_csv = summary.copy()
        if "best_params" in summary_for_csv.columns:
            summary_for_csv["best_params"] = summary_for_csv["best_params"].apply(
                lambda value: json.dumps(value, ensure_ascii=True, default=json_default)
            )
        summary_for_csv.to_csv(output_dir / "summary_comparatif.csv", index=False, encoding="utf-8-sig")
    return summary


def export_predictions(output_dir: Path, y_test, evaluations: dict[str, dict]) -> pd.DataFrame:
    predictions = pd.DataFrame({"y_true": pd.Series(y_test).reset_index(drop=True)})
    for result in evaluations.values():
        predictions = pd.concat(
            [predictions, result["prediction_df"].reset_index(drop=True)],
            axis=1,
        )
    predictions.to_csv(output_dir / "predictions.csv", index=False, encoding="utf-8-sig")
    return predictions


def export_operating_points(output_dir: Path, operating_points: dict[str, pd.DataFrame]) -> None:
    for name, table in operating_points.items():
        if table.empty:
            continue
        folder = model_output_dir(output_dir, name)
        table.to_csv(folder / "operating_points.csv", index=False, encoding="utf-8-sig")
