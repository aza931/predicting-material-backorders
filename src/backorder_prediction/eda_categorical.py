from __future__ import annotations

import re
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import chi2_contingency, fisher_exact


def _safe_filename(name: str) -> str:
    cleaned = re.sub(r'[<>:"/\\|?*\s]+', "_", str(name)).strip("_")
    return cleaned or "feature"


def _is_binary_01(series: pd.Series) -> bool:
    values = set(series.dropna().unique())
    return len(values) > 0 and values.issubset({0, 1, 0.0, 1.0})


def detect_binary_categorical_columns(
    data: pd.DataFrame,
    target: str,
    declared_categorical_columns: list[str] | None = None,
) -> list[str]:
    declared_categorical_columns = declared_categorical_columns or []

    binary_columns = [
        column for column in data.columns
        if column != target and _is_binary_01(data[column])
    ]

    return list(
        dict.fromkeys(
            [
                column
                for column in declared_categorical_columns + binary_columns
                if column in data.columns
                and column != target
                and _is_binary_01(data[column])
            ]
        )
    )


def categorical_vs_target_summary(
    data: pd.DataFrame,
    categorical_columns: list[str],
    target: str,
) -> pd.DataFrame:
    rows: list[dict] = []

    for column in categorical_columns:
        if column == target or column not in data.columns or not _is_binary_01(data[column]):
            continue

        tmp = data[[column, target]].dropna()
        if tmp.empty:
            continue

        table = pd.crosstab(tmp[column], tmp[target])
        table = table.reindex(index=[0.0, 1.0], columns=[0.0, 1.0], fill_value=0)

        n00 = int(table.loc[0.0, 0.0])
        n01 = int(table.loc[0.0, 1.0])
        n10 = int(table.loc[1.0, 0.0])
        n11 = int(table.loc[1.0, 1.0])
        n = int(table.values.sum())

        if n == 0:
            continue

        try:
            chi2, p_chi2, _, expected = chi2_contingency(table, correction=False)
            min_expected = float(expected.min())
            phi = float(np.sqrt(chi2 / n)) if n > 0 else np.nan
        except Exception:
            chi2 = np.nan
            p_chi2 = np.nan
            min_expected = np.nan
            phi = np.nan

        if pd.notna(min_expected) and min_expected < 5:
            try:
                odds_ratio_fisher, p_fisher = fisher_exact(table)
            except Exception:
                odds_ratio_fisher, p_fisher = np.nan, np.nan
        else:
            odds_ratio_fisher, p_fisher = np.nan, np.nan

        p_feat1_target0 = n10 / (n00 + n10) if (n00 + n10) > 0 else np.nan
        p_feat1_target1 = n11 / (n01 + n11) if (n01 + n11) > 0 else np.nan
        diff_prop = p_feat1_target1 - p_feat1_target0

        ratio_prop = (
            p_feat1_target1 / p_feat1_target0
            if p_feat1_target0 and p_feat1_target0 > 0
            else np.inf
        )

        p_target1_feat0 = n01 / (n00 + n01) if (n00 + n01) > 0 else np.nan
        p_target1_feat1 = n11 / (n10 + n11) if (n10 + n11) > 0 else np.nan

        relative_risk = (
            p_target1_feat1 / p_target1_feat0
            if p_target1_feat0 and p_target1_feat0 > 0
            else np.inf
        )

        odds_ratio = ((n11 + 0.1) * (n00 + 0.1)) / ((n10 + 0.1) * (n01 + 0.1))

        rows.append(
            {
                "feature": column,
                "n_feature0_target0": n00,
                "n_feature0_target1": n01,
                "n_feature1_target0": n10,
                "n_feature1_target1": n11,
                "pct_feature1_given_target0": p_feat1_target0 * 100,
                "pct_feature1_given_target1": p_feat1_target1 * 100,
                "diff_pct_feature1_target1_minus_target0": diff_prop * 100,
                "ratio_feature1_target1_over_target0": ratio_prop,
                "pct_target1_given_feature0": p_target1_feat0 * 100,
                "pct_target1_given_feature1": p_target1_feat1 * 100,
                "relative_risk_target1_feature1_vs_feature0": relative_risk,
                "odds_ratio": odds_ratio,
                "odds_ratio_fisher": odds_ratio_fisher,
                "chi2": chi2,
                "p_value_chi2": p_chi2,
                "phi_cramers_v": phi,
                "min_expected_count": min_expected,
                "p_value_fisher_if_needed": p_fisher,
                "n_total": n,
            }
        )

    if not rows:
        return pd.DataFrame()

    return (
        pd.DataFrame(rows)
        .sort_values("phi_cramers_v", ascending=False, na_position="last")
        .reset_index(drop=True)
    )


def categorical_distribution_by_target(
    data: pd.DataFrame,
    categorical_columns: list[str],
    target: str,
) -> pd.DataFrame:
    rows: list[dict] = []

    for column in categorical_columns:
        if column == target or column not in data.columns or not _is_binary_01(data[column]):
            continue

        counts_target_0 = (
            data.loc[data[target] == 0, column]
            .value_counts()
            .reindex([0.0, 1.0], fill_value=0)
        )
        counts_target_1 = (
            data.loc[data[target] == 1, column]
            .value_counts()
            .reindex([0.0, 1.0], fill_value=0)
        )

        percentages_target_0 = (
            counts_target_0 / counts_target_0.sum() * 100
            if counts_target_0.sum()
            else counts_target_0 * np.nan
        )
        percentages_target_1 = (
            counts_target_1 / counts_target_1.sum() * 100
            if counts_target_1.sum()
            else counts_target_1 * np.nan
        )

        for value in [0.0, 1.0]:
            rows.append(
                {
                    "feature": column,
                    "feature_value": int(value),
                    "count_given_target_0": int(counts_target_0.loc[value]),
                    "count_given_target_1": int(counts_target_1.loc[value]),
                    "pct_given_target_0": float(percentages_target_0.loc[value]),
                    "pct_given_target_1": float(percentages_target_1.loc[value]),
                }
            )

    return pd.DataFrame(rows)


def plot_categorical_target_proportions(
    data: pd.DataFrame,
    categorical_columns: list[str],
    target: str,
    figures_dir: Path,
    max_plots: int | None = None,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)
    plotted = 0

    for column in categorical_columns:
        if column == target or column not in data.columns or not _is_binary_01(data[column]):
            continue
        if max_plots is not None and plotted >= max_plots:
            break

        counts_0 = (
            data.loc[data[target] == 0, column]
            .value_counts()
            .reindex([0.0, 1.0], fill_value=0)
        )
        counts_1 = (
            data.loc[data[target] == 1, column]
            .value_counts()
            .reindex([0.0, 1.0], fill_value=0)
        )

        if counts_0.sum() == 0 or counts_1.sum() == 0:
            continue

        percentages_0 = counts_0 / counts_0.sum() * 100
        percentages_1 = counts_1 / counts_1.sum() * 100

        x = np.arange(2)
        width = 0.35
        fig, ax = plt.subplots(figsize=(7, 5))

        bars_0 = ax.bar(
            x - width / 2,
            percentages_0.values,
            width,
            edgecolor="black",
            color="skyblue",
            label="target = 0",
        )
        bars_1 = ax.bar(
            x + width / 2,
            percentages_1.values,
            width,
            edgecolor="black",
            color="salmon",
            label="target = 1",
        )

        for bar, pct in zip(bars_0, percentages_0.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{pct:.4f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        for bar, pct in zip(bars_1, percentages_1.values):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height(),
                f"{pct:.4f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

        max_height = max(percentages_0.max(), percentages_1.max())
        if pd.notna(max_height):
            ax.set_ylim(0, max_height * 1.18 + 1)

        ax.set_title(column)
        ax.set_xlabel("Valeur")
        ax.set_ylabel("Pourcentage")
        ax.set_xticks(x)
        ax.set_xticklabels(["0", "1"])
        ax.legend()

        plt.tight_layout()
        fig.savefig(figures_dir / f"categorical_{_safe_filename(column)}.png", dpi=150)
        plt.close(fig)
        plotted += 1


def plot_categorical_effect_summary(
    summary: pd.DataFrame,
    figures_dir: Path,
    top_n: int = 20,
) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    if summary.empty or "phi_cramers_v" not in summary.columns:
        return

    top = summary.head(top_n).copy()
    top = top.sort_values("phi_cramers_v", ascending=True)

    fig, ax = plt.subplots(figsize=(9, max(5, 0.35 * len(top))))
    ax.barh(
        top["feature"],
        top["phi_cramers_v"],
        edgecolor="black",
        color="skyblue",
    )
    ax.set_title("Variables binaires les plus liées à la cible")
    ax.set_xlabel("Phi / Cramer's V")
    ax.set_ylabel("Variable")
    plt.tight_layout()
    fig.savefig(figures_dir / "top_binary_features_phi_cramers_v.png", dpi=150)
    plt.close(fig)


def run_categorical_eda(
    data: pd.DataFrame,
    target: str,
    categorical_columns: list[str],
    output_dir: Path,
    max_plots: int | None = None,
) -> None:
    figures_dir = output_dir / "figures" / "categorical"
    tables_dir = output_dir / "tables"
    figures_dir.mkdir(parents=True, exist_ok=True)
    tables_dir.mkdir(parents=True, exist_ok=True)

    summary = categorical_vs_target_summary(
        data=data,
        categorical_columns=categorical_columns,
        target=target,
    )
    summary.to_csv(
        tables_dir / "categorical_feature_summary.csv",
        index=False,
        encoding="utf-8-sig",
    )

    distributions = categorical_distribution_by_target(
        data=data,
        categorical_columns=categorical_columns,
        target=target,
    )
    distributions.to_csv(
        tables_dir / "categorical_distribution_by_target.csv",
        index=False,
        encoding="utf-8-sig",
    )

    plot_categorical_target_proportions(
        data=data,
        categorical_columns=categorical_columns,
        target=target,
        figures_dir=figures_dir,
        max_plots=max_plots,
    )

    plot_categorical_effect_summary(summary=summary, figures_dir=figures_dir)

    print("\nCATEGORICAL FEATURE SUMMARY")
    if summary.empty:
        print("Aucune variable binaire/categorielle exploitable.")
    else:
        print(summary.head(20).to_string(index=False))
