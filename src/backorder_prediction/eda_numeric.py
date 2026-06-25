from __future__ import annotations

import math
import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import ks_2samp
from sklearn.metrics import roc_auc_score


TARGET_LABELS = {0: "disponible", 1: "pénurie"}


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", str(name)).strip("_")
    return cleaned or "feature"


def signed_log1p(series: pd.Series) -> pd.Series:
    return np.sign(series) * np.log1p(np.abs(series))


def _target_values(data: pd.DataFrame, target: str) -> tuple[int | float, int | float]:
    values = sorted(data[target].dropna().unique())
    if 0 in values and 1 in values:
        return 0, 1
    if len(values) < 2:
        raise ValueError("La cible doit contenir deux classes pour l'EDA.")
    return values[0], values[1]


def _mode_and_percentage(series: pd.Series) -> tuple[float, float]:
    series = series.dropna()
    if series.empty:
        return np.nan, np.nan
    counts = series.value_counts()
    mode = counts.index[0]
    pct = float((series == mode).mean() * 100)
    return float(mode), pct


def numeric_feature_summary(
    data: pd.DataFrame,
    numeric_columns: list[str],
    target: str,
    quantile_levels: tuple[float, ...] = (0.30, 0.70, 0.90),
) -> pd.DataFrame:
    class_0, class_1 = _target_values(data, target)
    rows: list[dict] = []

    for column in numeric_columns:
        if column == target or column not in data.columns:
            continue

        x0 = data.loc[data[target] == class_0, column].dropna()
        x1 = data.loc[data[target] == class_1, column].dropna()

        if x0.empty or x1.empty:
            continue

        x0_log = signed_log1p(x0)
        x1_log = signed_log1p(x1)

        mode_0, pct_mode_0 = _mode_and_percentage(x0)
        mode_1, pct_mode_1 = _mode_and_percentage(x1)

        pct_zero_0 = float((x0 == 0).mean() * 100)
        pct_zero_1 = float((x1 == 0).mean() * 100)

        try:
            ks_stat = float(ks_2samp(x0_log, x1_log).statistic)
        except Exception:
            ks_stat = np.nan

        tmp_auc = data[[column, target]].dropna()
        score = tmp_auc[column]
        y = tmp_auc[target]

        if score.nunique() > 1 and y.nunique() == 2:
            auc = float(roc_auc_score(y, score))
            auc_info = max(auc, 1 - auc)
            sens = "valeurs élevées -> pénurie" if auc >= 0.5 else "valeurs faibles -> pénurie"
        else:
            auc = np.nan
            auc_info = np.nan
            sens = "aucune variation"

        row = {
            "feature": column,
            "mean_0": float(x0.mean()),
            "mean_1": float(x1.mean()),
            "diff_mean_1_minus_0": float(x1.mean() - x0.mean()),
            "log_mean_0": float(x0_log.mean()),
            "log_mean_1": float(x1_log.mean()),
            "diff_log_mean_1_minus_0": float(x1_log.mean() - x0_log.mean()),
            "median_0": float(x0.median()),
            "median_1": float(x1.median()),
            "diff_median_1_minus_0": float(x1.median() - x0.median()),
            "most_freq_val_0": mode_0,
            "most_freq_val_1": mode_1,
            "pct_of_freq_val_0": pct_mode_0,
            "pct_of_freq_val_1": pct_mode_1,
            "diff_pct_mode_1_minus_0": pct_mode_1 - pct_mode_0,
            "pct_zero_0": pct_zero_0,
            "pct_zero_1": pct_zero_1,
            "diff_pct_zero_1_minus_0": pct_zero_1 - pct_zero_0,
            "ks_stat_log": ks_stat,
            "auc_univ": auc,
            "auc_univ_info": auc_info,
            "sens_auc": sens,
            "n_class_0": int(len(x0)),
            "n_class_1": int(len(x1)),
        }

        for q in quantile_levels:
            q_label = int(q * 100)
            q0 = float(np.quantile(x0, q, method="weibull"))
            q1 = float(np.quantile(x1, q, method="weibull"))
            row[f"q{q_label}_0"] = q0
            row[f"q{q_label}_1"] = q1
            row[f"diff_q{q_label}_1_minus_0"] = q1 - q0

        rows.append(row)

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values(["auc_univ_info", "ks_stat_log"], ascending=False)
        .reset_index(drop=True)
    )


def numeric_correlations_with_target(
    data: pd.DataFrame,
    numeric_columns: list[str],
    target: str,
) -> pd.DataFrame:
    usable_columns = [
        column for column in numeric_columns
        if column in data.columns and column != target
    ]

    if not usable_columns:
        return pd.DataFrame(columns=["feature", "correlation_with_target"])

    corr = (
        data[usable_columns + [target]]
        .corr(numeric_only=True)[target]
        .drop(labels=[target], errors="ignore")
        .sort_values(key=lambda values: values.abs(), ascending=False)
        .reset_index()
    )
    corr.columns = ["feature", "correlation_with_target"]
    return corr


def _balanced_class_samples(
    data: pd.DataFrame,
    column: str,
    target: str,
    random_state: int,
    sample_majority_to_positive: bool,
) -> tuple[pd.Series, pd.Series]:
    class_0, class_1 = _target_values(data, target)
    x0 = data.loc[data[target] == class_0, column].dropna()
    x1 = data.loc[data[target] == class_1, column].dropna()

    if sample_majority_to_positive and len(x0) > len(x1) and len(x1) > 0:
        x0 = x0.sample(n=len(x1), random_state=random_state)

    return x0, x1


def plot_numeric_distributions(
    data: pd.DataFrame,
    numeric_columns: list[str],
    target: str,
    figures_dir: Path,
    random_state: int = 42,
    sample_majority_to_positive: bool = True,
    max_plots: int | None = None,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plotted = 0

    for column in numeric_columns:
        if column == target or column not in data.columns:
            continue
        if max_plots is not None and plotted >= max_plots:
            break

        x0, x1 = _balanced_class_samples(
            data=data,
            column=column,
            target=target,
            random_state=random_state,
            sample_majority_to_positive=sample_majority_to_positive,
        )

        if x0.empty or x1.empty:
            continue

        x0_log = signed_log1p(x0)
        x1_log = signed_log1p(x1)
        x_all = pd.concat([x0_log, x1_log], axis=0).replace([np.inf, -np.inf], np.nan).dropna()

        if x_all.empty or math.isclose(float(x_all.min()), float(x_all.max())):
            continue

        bins = np.linspace(x_all.min(), x_all.max(), 51)
        fig, axes = plt.subplots(2, 1, figsize=(8, 5))

        axes[0].hist(
            x0_log,
            bins=bins,
            alpha=0.5,
            density=True,
            label=TARGET_LABELS.get(0, "target = 0"),
            color="skyblue",
            edgecolor="black",
        )
        axes[0].hist(
            x1_log,
            bins=bins,
            alpha=0.5,
            density=True,
            label=TARGET_LABELS.get(1, "target = 1"),
            color="salmon",
            edgecolor="black",
        )
        axes[0].set_title(f"Distribution de '{column}' selon la target")
        axes[0].set_xlabel(f"log(1 + |{column}|) avec signe")
        axes[0].set_ylabel("Densité de probabilité")
        axes[0].legend()

        q95 = x_all.quantile(0.95)
        if q95 <= x_all.min() or pd.isna(q95):
            plt.tight_layout()
            fig.savefig(figures_dir / f"distribution_{_safe_filename(column)}.png", dpi=150)
            plt.close(fig)
            plotted += 1
            continue

        x0_zoom = x0_log[x0_log <= q95]
        x1_zoom = x1_log[x1_log <= q95]
        x_all_zoom = pd.concat([x0_zoom, x1_zoom], axis=0).replace([np.inf, -np.inf], np.nan).dropna()

        if x_all_zoom.empty or math.isclose(float(x_all_zoom.min()), float(q95)):
            plt.tight_layout()
            fig.savefig(figures_dir / f"distribution_{_safe_filename(column)}.png", dpi=150)
            plt.close(fig)
            plotted += 1
            continue

        bins_zoom = np.linspace(x_all_zoom.min(), q95, 51)

        n0_zoom, _, _ = axes[1].hist(
            x0_zoom,
            bins=bins_zoom,
            alpha=0.5,
            density=True,
            label=TARGET_LABELS.get(0, "target = 0"),
            color="skyblue",
            edgecolor="black",
        )
        n1_zoom, _, _ = axes[1].hist(
            x1_zoom,
            bins=bins_zoom,
            alpha=0.5,
            density=True,
            label=TARGET_LABELS.get(1, "target = 1"),
            color="salmon",
            edgecolor="black",
        )

        heights = np.maximum(n0_zoom, n1_zoom)
        non_zero_heights = heights[heights > 0]
        if len(non_zero_heights) >= 2:
            y_max = np.sort(non_zero_heights)[-2]
            if y_max > 0:
                axes[1].set_ylim(0, y_max * 1.15)

        axes[1].set_title("Zoom sur les 95% plus petites valeurs")
        axes[1].set_xlabel(f"log(1 + |{column}|) avec signe")
        axes[1].set_ylabel("Densité de probabilité")
        axes[1].legend()

        plt.tight_layout()
        fig.savefig(figures_dir / f"distribution_{_safe_filename(column)}.png", dpi=150)
        plt.close(fig)
        plotted += 1


def _plot_correlation_heatmap(corr: pd.DataFrame, title: str, output_path: Path) -> None:
    if corr.empty:
        return

    n = len(corr.columns)
    size = max(8, min(18, 0.45 * n + 4))
    fig, ax = plt.subplots(figsize=(size, size * 0.85))
    image = ax.imshow(corr.values, vmin=-1, vmax=1, cmap="coolwarm")

    ax.set_xticks(np.arange(n))
    ax.set_yticks(np.arange(n))
    ax.set_xticklabels(corr.columns, rotation=90)
    ax.set_yticklabels(corr.index)

    for i in range(n):
        for j in range(n):
            value = corr.values[i, j]
            if pd.notna(value):
                ax.text(j, i, f"{value:.2f}", ha="center", va="center", fontsize=7)

    ax.set_title(title)
    fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    plt.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)


def plot_correlation_heatmaps(
    data: pd.DataFrame,
    numeric_columns: list[str],
    target: str,
    figures_dir: Path,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    usable_columns = [
        column for column in numeric_columns
        if column in data.columns and column != target
    ]

    if len(usable_columns) < 2:
        return

    _plot_correlation_heatmap(
        corr=data[usable_columns].corr(numeric_only=True),
        title="Corrélations - échantillon total",
        output_path=figures_dir / "correlations_total.png",
    )

    if 1 in set(data[target].unique()):
        _plot_correlation_heatmap(
            corr=data.loc[data[target] == 1, usable_columns].corr(numeric_only=True),
            title="Corrélations - target = 1",
            output_path=figures_dir / "correlations_target_1.png",
        )

    if 0 in set(data[target].unique()):
        _plot_correlation_heatmap(
            corr=data.loc[data[target] == 0, usable_columns].corr(numeric_only=True),
            title="Corrélations - target = 0",
            output_path=figures_dir / "correlations_target_0.png",
        )


def run_numeric_eda(
    data: pd.DataFrame,
    target: str,
    numeric_columns: list[str],
    output_dir: Path,
    random_state: int = 42,
    sample_majority_to_positive: bool = True,
    max_plots: int | None = None,
) -> None:
    figures_dir = output_dir / "figures" / "numeric"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary = numeric_feature_summary(data=data, numeric_columns=numeric_columns, target=target)
    summary.to_csv(tables_dir / "numeric_feature_summary.csv", index=False, encoding="utf-8-sig")

    correlations = numeric_correlations_with_target(data=data, numeric_columns=numeric_columns, target=target)
    correlations.to_csv(tables_dir / "numeric_correlations_with_target.csv", index=False, encoding="utf-8-sig")

    plot_numeric_distributions(
        data=data,
        numeric_columns=numeric_columns,
        target=target,
        figures_dir=figures_dir,
        random_state=random_state,
        sample_majority_to_positive=sample_majority_to_positive,
        max_plots=max_plots,
    )
    plot_correlation_heatmaps(data=data, numeric_columns=numeric_columns, target=target, figures_dir=figures_dir)

    print("\nNUMERIC FEATURE SUMMARY")
    if summary.empty:
        print("Aucune variable numerique exploitable.")
    else:
        print(summary.head(20).to_string(index=False))
