"""Train and evaluate the wearable-only XGBoost panic prediction model.

The default pipeline follows the original study's lifelog-only XGBoost setup:
- input: data/train/features.csv
- target: panic
- outer StratifiedKFold: 5 folds
- inner StratifiedKFold: 8 folds, using the final split as validation
- preprocessing: StandardScaler followed by MinMaxScaler
- imbalance handling: sklearn balanced sample weights passed to XGBoost
- hyperparameter search: Bayesian Optimization, 4 initial + 8 optimization calls

Every run writes to a fresh timestamped folder under outputs/.
"""

from __future__ import annotations

import argparse
import json
import os
import random
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from bayes_opt import BayesianOptimization
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.utils import class_weight
from xgboost import XGBClassifier


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_INPUT = PROJECT_ROOT / "data" / "train" / "features.csv"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs"

TARGET = "panic"
ID_COLUMNS = ["ID", "date"]


@dataclass(frozen=True)
class TrainConfig:
    input_path: str
    output_root: str
    seed: int
    outer_splits: int
    inner_splits: int
    bo_init_points: int
    bo_n_iter: int
    n_jobs: int
    compute_shap: bool
    save_models: bool
    save_bo_history: bool
    save_curve_data: bool


def set_global_seed(seed: int) -> None:
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)


def make_run_dir(output_root: Path) -> Path:
    run_id = datetime.now().strftime("xgboost_%Y%m%d_%H%M%S")
    run_dir = output_root / run_id
    suffix = 1
    while run_dir.exists():
        run_dir = output_root / f"{run_id}_{suffix:02d}"
        suffix += 1
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


def load_dataset(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path, dtype={"ID": "string", "date": "string"})
    required = {*ID_COLUMNS, TARGET}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in {path}: {sorted(missing)}")

    df = df.drop_duplicates(subset=ID_COLUMNS, keep="first").reset_index(drop=True)
    df[TARGET] = pd.to_numeric(df[TARGET], errors="raise").astype(int)
    labels = set(df[TARGET].unique())
    if labels - {0, 1}:
        raise ValueError(f"Expected binary panic labels 0/1, got {sorted(labels)}")

    feature_columns = [col for col in df.columns if col not in [*ID_COLUMNS, TARGET]]
    df[feature_columns] = df[feature_columns].apply(pd.to_numeric, errors="raise")
    return df


def split_inner_validation(
    train_pool: pd.DataFrame,
    y_train_pool: pd.Series,
    inner_splits: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray]:
    inner_kf = StratifiedKFold(
        n_splits=inner_splits,
        shuffle=True,
        random_state=seed,
    )
    train_inner_ix = test_inner_ix = None
    for train_ix, val_ix in inner_kf.split(train_pool, y_train_pool):
        train_inner_ix, test_inner_ix = train_ix, val_ix

    if train_inner_ix is None or test_inner_ix is None:
        raise RuntimeError("Failed to create inner train/validation split.")
    return train_inner_ix, test_inner_ix


def scale_split(
    x_train: pd.DataFrame,
    x_val: pd.DataFrame,
    x_test: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, StandardScaler, MinMaxScaler]:
    standard_scaler = StandardScaler()
    train_std = standard_scaler.fit_transform(x_train)
    val_std = standard_scaler.transform(x_val)
    test_std = standard_scaler.transform(x_test)

    minmax_scaler = MinMaxScaler()
    train_scaled = minmax_scaler.fit_transform(train_std)
    val_scaled = minmax_scaler.transform(val_std)
    test_scaled = minmax_scaler.transform(test_std)
    return train_scaled, val_scaled, test_scaled, standard_scaler, minmax_scaler


def build_xgb_model(params: dict[str, Any], seed: int, n_jobs: int, early_stopping: bool) -> XGBClassifier:
    model_params: dict[str, Any] = {
        "n_estimators": int(params["n_estimators"]),
        "max_depth": int(params["max_depth"]),
        "learning_rate": float(params["learning_rate"]),
        "colsample_bytree": float(params["colsample_bytree"]),
        "min_child_weight": int(params["min_child_weight"]),
        "objective": "binary:logistic",
        "eval_metric": "logloss",
        "scale_pos_weight": 1,
        "verbosity": 0,
        "random_state": seed,
        "n_jobs": n_jobs,
    }
    if early_stopping:
        model_params["early_stopping_rounds"] = 10
    return XGBClassifier(**model_params)


def tune_xgboost(
    x_train: np.ndarray,
    y_train: pd.Series,
    x_val: np.ndarray,
    y_val: pd.Series,
    sample_weights: np.ndarray,
    seed: int,
    n_jobs: int,
    init_points: int,
    n_iter: int,
) -> tuple[dict[str, float], pd.DataFrame]:
    pbounds = {
        "max_depth": (6, 9),
        "learning_rate": (0.00005, 0.001),
        "n_estimators": (100, 180),
        "colsample_bytree": (0.2, 0.4),
        "min_child_weight": (2, 4),
    }

    def objective(
        max_depth: float,
        learning_rate: float,
        n_estimators: float,
        colsample_bytree: float,
        min_child_weight: float,
    ) -> float:
        del min_child_weight
        params = {
            "max_depth": int(max_depth),
            "learning_rate": learning_rate,
            "n_estimators": int(n_estimators),
            "colsample_bytree": colsample_bytree,
            # The original CV function receives this parameter but fixes it to 3.
            "min_child_weight": 3,
        }
        model = build_xgb_model(params, seed=seed, n_jobs=n_jobs, early_stopping=True)
        model.fit(
            x_train,
            y_train,
            eval_set=[(x_val, y_val)],
            sample_weight=sample_weights,
            verbose=False,
        )
        proba = model.predict_proba(x_val)[:, 1]
        return average_precision_score(y_val, proba)

    optimizer = BayesianOptimization(
        f=objective,
        pbounds=pbounds,
        verbose=0,
        random_state=seed,
    )
    optimizer.maximize(init_points=init_points, n_iter=n_iter)

    history_rows = []
    for item in optimizer.res:
        row = {"target": item["target"]}
        row.update(item["params"])
        history_rows.append(row)

    return optimizer.max["params"], pd.DataFrame(history_rows)


def calculate_metrics(y_true: pd.Series, predicted: np.ndarray, proba: np.ndarray) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, predicted, labels=[0, 1]).ravel()
    return {
        "accuracy": accuracy_score(y_true, predicted),
        "roc_auc": roc_auc_score(y_true, proba),
        "average_precision": average_precision_score(y_true, proba),
        "precision": precision_score(y_true, predicted, zero_division=0),
        "recall": recall_score(y_true, predicted, zero_division=0),
        "f1": f1_score(y_true, predicted, zero_division=0),
        "tn": tn,
        "fp": fp,
        "fn": fn,
        "tp": tp,
    }


def confidence_interval(values: pd.Series) -> tuple[float, float, float]:
    arr = values.to_numpy(dtype=float)
    mean = float(np.mean(arr))
    if len(arr) <= 1:
        return mean, np.nan, np.nan
    sem = float(np.std(arr, ddof=1) / np.sqrt(len(arr)))
    # t critical for df=4, 95% two-sided. Keeps scipy out of the train script.
    t_critical_95 = 2.7764451051977987 if len(arr) == 5 else 1.96
    margin = t_critical_95 * sem
    return mean, mean - margin, mean + margin


def save_curves(predictions: pd.DataFrame, run_dir: Path, save_curve_data: bool) -> None:
    y_true = predictions["y_true"]
    proba = predictions["y_proba"]

    fpr, tpr, _ = roc_curve(y_true, proba)
    roc_auc = roc_auc_score(y_true, proba)

    precision, recall, _ = precision_recall_curve(y_true, proba)
    avg_precision = average_precision_score(y_true, proba)
    if save_curve_data:
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(run_dir / "roc_curve.csv", index=False)
        pd.DataFrame({"precision": precision, "recall": recall}).to_csv(
            run_dir / "pr_curve.csv", index=False
        )

    plt.figure(figsize=(5, 5))
    plt.plot(fpr, tpr, label=f"ROC-AUC = {roc_auc:.3f}")
    plt.plot([0, 1], [0, 1], linestyle="--", color="gray", linewidth=1)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.legend(loc="lower right")
    plt.tight_layout()
    plt.savefig(run_dir / "roc_curve.png", dpi=200)
    plt.close()

    plt.figure(figsize=(5, 5))
    plt.plot(recall, precision, label=f"AP = {avg_precision:.3f}")
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.legend(loc="lower left")
    plt.tight_layout()
    plt.savefig(run_dir / "pr_curve.png", dpi=200)
    plt.close()


def save_feature_importance(
    models: list[XGBClassifier],
    feature_columns: list[str],
    run_dir: Path,
) -> None:
    rows = []
    for fold, model in enumerate(models):
        booster = model.get_booster()
        score = booster.get_score(importance_type="gain")
        for index, feature_name in enumerate(feature_columns):
            rows.append(
                {
                    "fold": fold,
                    "feature": feature_name,
                    "gain": score.get(f"f{index}", 0.0),
                }
            )

    importance = pd.DataFrame(rows)
    (
        importance.groupby("feature")["gain"]
        .mean()
        .sort_values(ascending=False)
        .reset_index()
        .to_csv(run_dir / "feature_importance_gain_mean.csv", index=False)
    )


def maybe_save_shap(
    models: list[XGBClassifier],
    scaled_test_sets: list[np.ndarray],
    raw_test_sets: list[pd.DataFrame],
    feature_columns: list[str],
    run_dir: Path,
    compute_shap: bool,
) -> None:
    if not compute_shap:
        return

    try:
        import shap
    except Exception as exc:
        (run_dir / "shap_error.txt").write_text(str(exc), encoding="utf-8")
        return

    shap_rows = []
    all_shap_values = []
    all_raw_tests = []
    for fold, (model, x_test, raw_x_test) in enumerate(
        zip(models, scaled_test_sets, raw_test_sets)
    ):
        try:
            explainer = shap.TreeExplainer(model, feature_perturbation="interventional")
            values = explainer.shap_values(x_test, check_additivity=False)
            all_shap_values.append(values)
            all_raw_tests.append(raw_x_test)
            mean_abs = np.mean(np.abs(values), axis=0)
            for feature, value in zip(feature_columns, mean_abs):
                shap_rows.append(
                    {"fold": fold, "feature": feature, "mean_abs_shap": float(value)}
                )
        except Exception as exc:
            (run_dir / f"shap_error_fold_{fold}.txt").write_text(str(exc), encoding="utf-8")

    if shap_rows:
        shap_df = pd.DataFrame(shap_rows)
        (
            shap_df.groupby("feature")["mean_abs_shap"]
            .mean()
            .sort_values(ascending=False)
            .reset_index()
            .to_csv(run_dir / "shap_mean_abs.csv", index=False)
        )

    if all_shap_values:
        shap_values = np.vstack(all_shap_values)
        # SHAP values are computed on scaled model inputs, but plot colors should
        # reflect the original feature values, matching the original study plots.
        shap_features = pd.concat(all_raw_tests, ignore_index=True)

        shap.summary_plot(
            shap_values,
            shap_features,
            max_display=20,
            show=False,
            plot_size=(7.5, 6.5),
        )
        plt.tight_layout()
        plt.savefig(run_dir / "shap_summary_top20.png", dpi=300, bbox_inches="tight")
        plt.close()

        shap.summary_plot(
            shap_values,
            shap_features,
            max_display=20,
            show=False,
            plot_type="bar",
            plot_size=(7.5, 6.5),
        )
        plt.tight_layout()
        plt.savefig(run_dir / "shap_bar_top20.png", dpi=300, bbox_inches="tight")
        plt.close()


def train_pipeline(config: TrainConfig) -> tuple[Path, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    set_global_seed(config.seed)
    input_path = Path(config.input_path)
    output_root = Path(config.output_root)
    run_dir = make_run_dir(output_root)

    (run_dir / "config.json").write_text(
        json.dumps(asdict(config), indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    df = load_dataset(input_path)
    feature_columns = [col for col in df.columns if col not in [*ID_COLUMNS, TARGET]]
    (run_dir / "feature_columns.json").write_text(
        json.dumps(feature_columns, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    df[TARGET].value_counts().sort_index().rename_axis("panic").reset_index(
        name="count"
    ).to_csv(run_dir / "label_distribution.csv", index=False)

    y = df[TARGET]
    outer_kf = StratifiedKFold(
        n_splits=config.outer_splits,
        shuffle=True,
        random_state=config.seed,
    )

    metrics_rows = []
    prediction_rows = []
    best_param_rows = []
    models = []
    scaled_test_sets = []
    raw_test_sets = []

    for fold, (train_outer_ix, test_outer_ix) in enumerate(outer_kf.split(df, y)):
        train_pool = df.iloc[train_outer_ix].copy()
        test_df = df.iloc[test_outer_ix].copy()
        y_train_pool = y.iloc[train_outer_ix]
        y_test = y.iloc[test_outer_ix]

        train_inner_ix, val_ix = split_inner_validation(
            train_pool,
            y_train_pool,
            inner_splits=config.inner_splits,
            seed=config.seed,
        )

        train_df = train_pool.iloc[train_inner_ix].copy()
        val_df = train_pool.iloc[val_ix].copy()
        y_train = train_df[TARGET]
        y_val = val_df[TARGET]

        x_train = train_df[feature_columns]
        x_val = val_df[feature_columns]
        x_test = test_df[feature_columns]
        x_train_scaled, x_val_scaled, x_test_scaled, standard_scaler, minmax_scaler = scale_split(
            x_train,
            x_val,
            x_test,
        )

        sample_weights = class_weight.compute_sample_weight(
            class_weight="balanced",
            y=y_train,
        )

        best_params, bo_history = tune_xgboost(
            x_train_scaled,
            y_train,
            x_val_scaled,
            y_val,
            sample_weights,
            seed=config.seed,
            n_jobs=config.n_jobs,
            init_points=config.bo_init_points,
            n_iter=config.bo_n_iter,
        )
        bo_history.insert(0, "fold", fold)
        if config.save_bo_history:
            bo_history.to_csv(run_dir / f"bayes_history_fold_{fold}.csv", index=False)

        model_params = {
            "n_estimators": int(best_params["n_estimators"]),
            "max_depth": int(best_params["max_depth"]),
            "learning_rate": float(best_params["learning_rate"]),
            "colsample_bytree": float(best_params["colsample_bytree"]),
            "min_child_weight": int(best_params["min_child_weight"]),
        }
        best_param_rows.append({"fold": fold, **model_params})

        model = build_xgb_model(
            model_params,
            seed=config.seed,
            n_jobs=config.n_jobs,
            early_stopping=False,
        )
        model.fit(
            x_train_scaled,
            y_train,
            eval_set=[(x_val_scaled, y_val)],
            sample_weight=sample_weights,
            verbose=False,
        )

        proba = model.predict_proba(x_test_scaled)[:, 1]
        predicted = model.predict(x_test_scaled)
        metrics = calculate_metrics(y_test, predicted, proba)
        metrics_rows.append(
            {
                "fold": fold,
                "train_rows": len(train_df),
                "validation_rows": len(val_df),
                "test_rows": len(test_df),
                "train_positive": int(y_train.sum()),
                "validation_positive": int(y_val.sum()),
                "test_positive": int(y_test.sum()),
                **metrics,
            }
        )

        fold_predictions = test_df[ID_COLUMNS].copy()
        fold_predictions["fold"] = fold
        fold_predictions["y_true"] = y_test.to_numpy()
        fold_predictions["y_pred"] = predicted
        fold_predictions["y_proba"] = proba
        prediction_rows.append(fold_predictions)

        if config.save_models:
            fold_dir = run_dir / f"fold_{fold}"
            fold_dir.mkdir()
            joblib.dump(model, fold_dir / "model.joblib")
            joblib.dump(standard_scaler, fold_dir / "standard_scaler.joblib")
            joblib.dump(minmax_scaler, fold_dir / "minmax_scaler.joblib")

        models.append(model)
        scaled_test_sets.append(x_test_scaled)
        raw_test_sets.append(x_test.reset_index(drop=True))

    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(run_dir / "metrics_by_fold.csv", index=False)

    metric_columns = [
        "accuracy",
        "roc_auc",
        "average_precision",
        "precision",
        "recall",
        "f1",
    ]
    summary_rows = []
    for metric in metric_columns:
        mean, low, high = confidence_interval(metrics_df[metric])
        summary_rows.append(
            {"metric": metric, "mean": mean, "ci95_low": low, "ci95_high": high}
        )
    pd.DataFrame(summary_rows).to_csv(run_dir / "metrics_summary.csv", index=False)

    predictions = pd.concat(prediction_rows, ignore_index=True)
    predictions.to_csv(run_dir / "predictions.csv", index=False)
    pd.DataFrame(best_param_rows).to_csv(run_dir / "best_params_by_fold.csv", index=False)

    save_curves(predictions, run_dir, save_curve_data=config.save_curve_data)
    save_feature_importance(models, feature_columns, run_dir)
    maybe_save_shap(
        models,
        scaled_test_sets,
        raw_test_sets,
        feature_columns,
        run_dir,
        config.compute_shap,
    )

    importance_summary = pd.read_csv(run_dir / "feature_importance_gain_mean.csv")
    return run_dir, pd.DataFrame(summary_rows), metrics_df, importance_summary


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train wearable-only XGBoost model.")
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

    print("\n=== XGBoost Training Complete ===")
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
