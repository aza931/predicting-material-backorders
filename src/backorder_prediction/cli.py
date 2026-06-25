from __future__ import annotations

import argparse
from pathlib import Path

from .config import DEFAULT_MODELS, DEFAULT_TARGET_COLUMN, RunConfig
from .models import MODEL_SPECS
from .workflow import run_workflow


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Workflow CPU pour la prediction des material backorders.",
    )
    parser.add_argument("--data-dir", type=Path, default=Path("data"))
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"))
    parser.add_argument("--target-column", default=DEFAULT_TARGET_COLUMN)
    parser.add_argument("--sample-majority", type=int, default=1_600_000)
    parser.add_argument("--sample-minority", type=int, default=11_200)
    parser.add_argument("--no-sampling", action="store_true")
    parser.add_argument("--test-size", type=float, default=0.30)
    parser.add_argument("--cv-splits", type=int, default=3)
    parser.add_argument("--random-state", type=int, default=42)
    parser.add_argument(
        "--models",
        nargs="+",
        default=list(DEFAULT_MODELS),
        choices=sorted(MODEL_SPECS),
        help="Modeles CPU a entrainer.",
    )
    parser.add_argument("--n-iter", type=int, default=20)
    parser.add_argument("--n-jobs", type=int, default=-1)
    parser.add_argument("--no-cascade", action="store_true")
    parser.add_argument("--run-rfecv", action="store_true")
    parser.add_argument("--run-learning-curves", action="store_true")
    parser.add_argument("--no-export", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    sample_majority = None if args.no_sampling else args.sample_majority
    sample_minority = None if args.no_sampling else args.sample_minority

    config = RunConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        target_column=args.target_column,
        sample_majority=sample_majority,
        sample_minority=sample_minority,
        test_size=args.test_size,
        cv_splits=args.cv_splits,
        random_state=args.random_state,
        models=tuple(args.models),
        n_iter=args.n_iter,
        n_jobs=args.n_jobs,
        run_cascade=not args.no_cascade,
        run_rfecv=args.run_rfecv,
        run_learning_curves=args.run_learning_curves,
        export_results=not args.no_export,
    )
    run_workflow(config)
    return 0
