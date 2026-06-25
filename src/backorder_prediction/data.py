from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
from pandas.api.types import is_numeric_dtype, is_object_dtype, is_string_dtype

from .config import DEFAULT_TARGET_COLUMN


@dataclass(frozen=True)
class PreparedDataset:
    frame: pd.DataFrame
    features: list[str]
    target: str
    numeric_columns: list[str]
    categorical_columns: list[str]
    X: pd.DataFrame
    y: pd.Series


def find_csv_files(data_dir: Path) -> list[Path]:
    csv_files = sorted(Path(data_dir).glob("*.csv"))
    if not csv_files:
        raise FileNotFoundError(
            f"Aucun fichier CSV trouve dans {Path(data_dir).resolve()}."
        )
    return csv_files


def load_csv_files(data_dir: Path) -> pd.DataFrame:
    frames = [
        pd.read_csv(csv_file, low_memory=False)
        for csv_file in find_csv_files(data_dir)
    ]
    return pd.concat(frames, axis=0, ignore_index=True)


def _resolve_target_column(frame: pd.DataFrame, target_column: str | None) -> str:
    if target_column and target_column in frame.columns:
        return target_column
    if DEFAULT_TARGET_COLUMN in frame.columns:
        return DEFAULT_TARGET_COLUMN
    return str(frame.columns[-1])


def clean_raw_data(raw_data: pd.DataFrame, target_column: str | None) -> tuple[pd.DataFrame, str, list[str], list[str]]:
    data = raw_data.copy()
    columns = list(data.columns)
    if not columns:
        raise ValueError("Le dataset est vide.")

    target = _resolve_target_column(data, target_column)
    sku_column = columns[0]

    if sku_column in data.columns:
        data = data.drop(columns=[sku_column])

    numeric_columns = [
        col for col in data.columns
        if is_numeric_dtype(data[col])
    ]
    categorical_columns = [
        col for col in data.columns
        if is_object_dtype(data[col]) or is_string_dtype(data[col])
    ]

    if len(data.columns) >= 2:
        data = data.dropna(subset=[data.columns[-2]]) 

    for column in numeric_columns[1:]: 
        if column in data.columns:
            data.loc[data[column] < 0, column] = pd.NA

    yes_no_map = {"Yes": 1, "No": 0, "yes": 1, "no": 0}

    existing_categorical = [col for col in categorical_columns if col in data.columns]

    for column in existing_categorical:
        normalized = data[column].astype("string").str.strip()
        converted = normalized.map(yes_no_map)
        
        unknown_values = normalized[converted.isna() & normalized.notna()].unique()
        
        if len(unknown_values) > 0:
            raise ValueError(
                f"Valeurs categorielles inattendues dans {column}: {list(unknown_values)}"
            )
        data[column] = converted
        
    data = data.astype(float)
    data = data.dropna().reset_index(drop=True)

    if target not in data.columns:
        raise ValueError(f"Colonne cible absente apres nettoyage: {target}")

    categorical_features = [
        col for col in categorical_columns
        if col in data.columns and col != target
    ]
    numeric_features = [
        col for col in numeric_columns
        if col in data.columns and col != target
    ]

    return data, target, numeric_features, categorical_features


def sample_backorder_data(
    data: pd.DataFrame,
    target: str,
    sample_majority: int | None,
    sample_minority: int | None,
    random_state: int,
) -> pd.DataFrame:
    majority = data[data[target] == 0]
    minority = data[data[target] == 1]

    if majority.empty or minority.empty:
        raise ValueError("Le dataset doit contenir les classes 0 et 1.")

    if sample_majority is not None and sample_majority < len(majority):
        majority = majority.sample(n=sample_majority, random_state=random_state)

    if sample_minority is not None and sample_minority < len(minority):
        minority = minority.sample(n=sample_minority, random_state=random_state)

    sampled = pd.concat([majority, minority], axis=0, ignore_index=True)
    return sampled.sample(frac=1, random_state=random_state).reset_index(drop=True)


def prepare_dataset(
    data_dir: Path,
    target_column: str | None,
    sample_majority: int | None,
    sample_minority: int | None,
    random_state: int,
) -> PreparedDataset:
    raw_data = load_csv_files(data_dir)
    data, target, numeric_columns, categorical_columns = clean_raw_data(
        raw_data=raw_data,
        target_column=target_column,
    )
    sampled = sample_backorder_data(
        data=data,
        target=target,
        sample_majority=sample_majority,
        sample_minority=sample_minority,
        random_state=random_state,
    )

    features = [col for col in sampled.columns if col != target]
    X = sampled[features].copy()
    y = sampled[target].astype(int).copy()

    return PreparedDataset(
        frame=sampled,
        features=features,
        target=target,
        numeric_columns=numeric_columns,
        categorical_columns=categorical_columns,
        X=X,
        y=y,
    )
