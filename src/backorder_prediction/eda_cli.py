from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from .config import DEFAULT_TARGET_COLUMN, RANDOM_STATE
from .data import clean_raw_data, load_csv_files
from .eda_categorical import detect_binary_categorical_columns, run_categorical_eda
from .eda_numeric import run_numeric_eda


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Analyse exploratoire des relations entre les variables et la cible."
    )
    parser.add_argument(
        "analysis",
        choices=["numeric", "categorical", "all"],
        help="Type d'analyse EDA a lancer.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs/eda"))
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    parser.add_argument("--random-state", type=int, default=RANDOM_STATE)
    parser.add_argument(
        "--no-balanced-plot-sample",
        action="store_true",
        help="Desactive l'echantillonnage de la classe majoritaire pour les histogrammes.",
    )
    parser.add_argument(
        "--max-categorical-plots",
        type=int,
        default=None,
        help="Nombre maximal de variables binaires a visualiser.",
    )
    parser.add_argument(
        "--max-numeric-plots",
        type=int,
        default=None,
        help="Nombre maximal de variables numeriques a visualiser.",
    )
    return parser


def _write_column_inventory(
    output_dir: Path,
    target: str,
    numeric_columns: list[str],
    categorical_columns: list[str],
    binary_categorical_columns: list[str],
) -> None:
    tables_dir = output_dir / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)

    inventory = pd.DataFrame(
        {
            "target": [target],
            "n_numeric_columns": [len(numeric_columns)],
            "n_original_categorical_columns": [len(categorical_columns)],
            "n_binary_categorical_columns": [len(binary_categorical_columns)],
            "numeric_columns": [";".join(numeric_columns)],
            "original_categorical_columns": [";".join(categorical_columns)],
            "binary_categorical_columns": [";".join(binary_categorical_columns)],
        }
    )
    inventory.to_csv(
        tables_dir / "eda_column_inventory.csv",
        index=False,
        encoding="utf-8-sig",
    )


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    raw_data = load_csv_files(args.data_dir)
    data, target, numeric_columns, categorical_columns = clean_raw_data(
        raw_data=raw_data,
        target_column=args.target_column,
    )

    args.output_dir.mkdir(parents=True, exist_ok=True)

    binary_categorical_columns = detect_binary_categorical_columns(
        data=data,
        target=target,
        declared_categorical_columns=categorical_columns,
    )

    _write_column_inventory(
        output_dir=args.output_dir,
        target=target,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        binary_categorical_columns=binary_categorical_columns,
    )

    print("=" * 80)
    print("EDA - dataset nettoye")
    print("=" * 80)
    print(f"Nombre de lignes: {len(data):,}".replace(",", " "))
    print(f"Cible: {target}")
    print(f"Colonnes numeriques: {len(numeric_columns)}")
    print(f"Colonnes binaires analysees comme categories: {len(binary_categorical_columns)}")
    print(f"Dossier de sortie: {args.output_dir}")

    if args.analysis in {"numeric", "all"}:
        run_numeric_eda(
            data=data,
            target=target,
            numeric_columns=numeric_columns,
            output_dir=args.output_dir,
            random_state=args.random_state,
            sample_majority_to_positive=not args.no_balanced_plot_sample,
            max_plots=args.max_numeric_plots,
        )

    if args.analysis in {"categorical", "all"}:
        run_categorical_eda(
            data=data,
            target=target,
            categorical_columns=binary_categorical_columns,
            output_dir=args.output_dir,
            max_plots=args.max_categorical_plots,
        )

    print("\nEDA terminee.")
    return 0
