"""Train XGBoost using features_plus_hr.csv as input.

This wrapper keeps the existing training pipeline unchanged and only sets the
default input feature table to data/train/features_plus_hr.csv.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from train_xgboost import DEFAULT_OUTPUT_ROOT, TrainConfig, train_pipeline


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "train" / "features_plus_hr.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train XGBoost model with features_plus_hr.csv."
    )
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--outer-splits", type=int, default=5)
    parser.add_argument("--inner-splits", type=int, default=8)
    parser.add_argument("--bo-init-points", type=int, default=4)
    parser.add_argument("--bo-n-iter", type=int, default=8)
    parser.add_argument("--n-jobs", type=int, default=1)
    parser.add_argument(
        "--compute-shap",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Compute SHAP mean absolute values after training. Default: true.",
    )
    parser.add_argument(
        "--save-models",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save fold models and scalers. Default: false.",
    )
    parser.add_argument(
        "--save-bo-history",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save Bayesian optimization trial history for each fold. Default: false.",
    )
    parser.add_argument(
        "--save-curve-data",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Save raw ROC/PR curve CSV data. Default: false.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = TrainConfig(
        input_path=str(args.input),
        output_root=str(args.output_root),
        seed=args.seed,
        outer_splits=args.outer_splits,
        inner_splits=args.inner_splits,
        bo_init_points=args.bo_init_points,
        bo_n_iter=args.bo_n_iter,
        n_jobs=args.n_jobs,
        compute_shap=args.compute_shap,
        save_models=args.save_models,
        save_bo_history=args.save_bo_history,
        save_curve_data=args.save_curve_data,
    )
    run_dir, metrics_summary, metrics_by_fold, importance_summary = train_pipeline(config)

    del metrics_by_fold

    print("\n=== XGBoost HR Plus Training Complete ===")
    print(f"Input: {args.input}")
    print(f"Output: {run_dir}")
    print("\nPerformance metrics")
    display_metrics = metrics_summary.copy()
    for col in ["mean", "ci95_low", "ci95_high"]:
        display_metrics[col] = display_metrics[col].map(lambda value: f"{value:.3f}")
    print(display_metrics.to_string(index=False))

    print("\nTop 5 gain features")
    top_features = importance_summary.head(5).copy()
    top_features["gain"] = top_features["gain"].map(lambda value: f"{value:.3f}")
    print(top_features.to_string(index=False))


if __name__ == "__main__":
    main()

