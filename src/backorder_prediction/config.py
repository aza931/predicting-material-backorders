from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


RANDOM_STATE = 42
DEFAULT_TARGET_COLUMN = "went_on_backorder"
DEFAULT_MODELS = ("decision_tree",)


@dataclass(frozen=True)
class RunConfig:
    data_dir: Path = Path("data")
    output_dir: Path = Path("outputs")
    target_column: str | None = DEFAULT_TARGET_COLUMN
    sample_majority: int | None = 1_600_000
    sample_minority: int | None = 11_200
    test_size: float = 0.30
    cv_splits: int = 3
    random_state: int = RANDOM_STATE
    models: tuple[str, ...] = DEFAULT_MODELS
    n_iter: int = 20
    n_jobs: int = -1
    run_cascade: bool = True
    run_rfecv: bool = False
    run_learning_curves: bool = False
    export_results: bool = True
    make_pr_tables: bool = True
