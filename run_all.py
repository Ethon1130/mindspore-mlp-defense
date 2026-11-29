"""One-command experiment runner.

Usage:
    python run_all.py                 # full experiment
    python run_all.py --skip-cv       # skip the 5-fold CV (faster smoke test)
    python run_all.py --force-download
"""
from __future__ import annotations

import argparse
import json
import time

import joblib
import mindspore as ms
import pandas as pd

import config
import data
import evaluate
import train_ms
from models import build_baselines

BASELINE_ORDER = ["LogisticRegression", "DecisionTree", "RandomForest", "DummyMajority"]


def _print_split(name: str, frame: pd.DataFrame) -> None:
    rate = float(frame[config.TARGET].mean())
    print(f"[split] {name:10s} n={len(frame):5d} positive_rate={rate:.3f}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Online Shoppers Purchasing Intention")
    parser.add_argument("--force-download", action="store_true")
    parser.add_argument("--skip-cv", action="store_true", help="skip 5-fold CV")
    args = parser.parse_args()

    t0 = time.time()
    for directory in (config.RAW_DIR, config.FIG_DIR, config.MODEL_DIR):
        directory.mkdir(parents=True, exist_ok=True)
    evaluate.setup_style()
    train_ms.init_context()

    df, data_summary = data.load_dataset(force_download=args.force_download)
    print(
        f"[data] rows={data_summary['n_rows']} "
        f"(raw={data_summary['n_raw_rows']}, duplicates_removed={data_summary['n_duplicates_removed']}) "
        f"positive_rate={data_summary['positive_rate']:.3f}"
    )

    train, val, test, train_pool = data.split_holdout(df)
    _print_split("train", train)
    _print_split("val", val)
    _print_split("test", test)
    _print_split("train_pool", train_pool)

    X_train, y_train, X_val, y_val, X_test, y_test, feature_names, preprocessor = data.fit_transform(
        train, val, test
    )
    print(f"[features] {X_train.shape[1]} columns after one-hot encoding")

    # ------------------------------------------------------------------ EDA
    evaluate.plot_class_distribution(df, config.FIG_DIR / "01_class_distribution.png")
    evaluate.plot_correlation_heatmap(train, config.FIG_DIR / "02_numeric_correlation.png")

    # ------------------------------------------------------------ baselines
    results: dict[str, dict[str, object]] = {}
    rows: list[dict[str, object]] = []
    baselines = build_baselines()

    for name in BASELINE_ORDER:
        model = baselines[name]
        print(f"[baseline] training {name} ...")
        model.fit(X_train, y_train)
        val_probs = model.predict_proba(X_val)[:, 1]
        threshold, _ = evaluate.find_best_threshold(y_val, val_probs)
        test_probs = model.predict_proba(X_test)[:, 1]
        metrics = evaluate.metrics_at_threshold(y_test, test_probs, threshold)
        metrics["model"] = name
        rows.append(metrics)
        results[name] = {
            "model": model,
            "val_probs": val_probs,
            "test_probs": test_probs,
            "threshold": threshold,
        }

    # ---------------------------------------------------------- MindSpore MLP
    print("[mindspore] training MLP ...")
    net, history, val_probs_mlp, info = train_ms.train_mlp(
        X_train, y_train, X_val, y_val, verbose=True
    )
    threshold_mlp, _ = evaluate.find_best_threshold(y_val, val_probs_mlp)
    test_probs_mlp = train_ms.predict_proba(net, X_test)
    mlp_metrics = evaluate.metrics_at_threshold(y_test, test_probs_mlp, threshold_mlp)
    mlp_metrics["model"] = "MindSporeMLP"
    rows.append(mlp_metrics)
    results["MindSporeMLP"] = {
        "model": net,
        "val_probs": val_probs_mlp,
        "test_probs": test_probs_mlp,
        "threshold": threshold_mlp,
    }
    print(
        f"[mindspore] best_epoch={info['best_epoch']} "
        f"pos_weight={info['pos_weight']:.2f} threshold={threshold_mlp:.2f}"
    )

    # ------------------------------------------------------- 5-fold CV (MLP)
    cv_df = pd.DataFrame()
    if not args.skip_cv:
        print(f"[cv] nested {config.N_FOLDS}-fold cross-validation on the training pool ...")
        cv_df = train_ms.cross_validate(train_pool, verbose=True)
        cv_df.to_csv(config.RESULTS_DIR / "cv_metrics.csv", index=False)
        metric_cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "pr_auc"]
        cv_summary = (
            cv_df[metric_cols]
            .agg(["mean", "std"])
            .T.reset_index()
            .rename(columns={"index": "metric"})
        )
        cv_summary.to_csv(config.RESULTS_DIR / "cv_summary.csv", index=False)
        print("[cv] mean +/- std on the 5 fold-validation sets:")
        for _, row in cv_summary.iterrows():
            print(f"       {row['metric']:10s} {row['mean']:.4f} +/- {row['std']:.4f}")

    # -------------------------------------------------------------- results
    metrics_df = pd.DataFrame(rows)
    ordered = BASELINE_ORDER + ["MindSporeMLP"]
    metrics_df["model"] = pd.Categorical(metrics_df["model"], categories=ordered, ordered=True)
    metrics_df = metrics_df.sort_values("model").reset_index(drop=True)
    columns = [
        "model", "threshold", "accuracy", "precision", "recall", "f1",
        "f1_at_0.5", "roc_auc", "pr_auc", "tn", "fp", "fn", "tp",
        "predicted_positive_rate",
    ]
    metrics_df = metrics_df[columns]
    metrics_df.to_csv(config.RESULTS_DIR / "metrics.csv", index=False)

    # --------------------------------------------------------------- figures
    compare_models = ["LogisticRegression", "DecisionTree", "RandomForest", "MindSporeMLP"]
    test_curves = {name: (y_test, results[name]["test_probs"]) for name in compare_models}
    cm_results = {
        name: (y_test, results[name]["test_probs"], results[name]["threshold"])
        for name in compare_models
    }

    evaluate.plot_model_comparison(metrics_df, config.FIG_DIR / "03_model_comparison.png")
    evaluate.plot_roc_curves(test_curves, config.FIG_DIR / "04_roc_curves.png")
    evaluate.plot_pr_curves(test_curves, config.FIG_DIR / "05_pr_curves.png")
    evaluate.plot_confusion_matrices(cm_results, config.FIG_DIR / "06_confusion_matrices.png")
    evaluate.plot_threshold_curve(
        y_val, val_probs_mlp, threshold_mlp, config.FIG_DIR / "07_threshold_curve.png"
    )
    evaluate.plot_training_curve(history, config.FIG_DIR / "08_training_curve.png")
    evaluate.plot_rf_importance(
        results["RandomForest"]["model"], feature_names, config.FIG_DIR / "09_rf_importance.png"
    )

    # --------------------------------------------------------- saved artifacts
    ms.save_checkpoint(net, str(config.MODEL_DIR / "mlp_final.ckpt"))
    joblib.dump(preprocessor, config.MODEL_DIR / "preprocessor.joblib")
    (config.MODEL_DIR / "feature_names.txt").write_text("\n".join(feature_names), encoding="utf-8")

    run_info = {
        "data": data_summary,
        "split": {
            "train": len(train),
            "validation": len(val),
            "test": len(test),
            "train_pool_for_cv": len(train_pool),
        },
        "encoded_features": len(feature_names),
        "mlp": info,
        "threshold": float(threshold_mlp),
        "config": {
            "hidden_dims": list(config.HIDDEN_DIMS),
            "dropout": config.DROPOUT,
            "learning_rate": config.LEARNING_RATE,
            "weight_decay": config.WEIGHT_DECAY,
            "batch_size": config.BATCH_SIZE,
            "max_epochs": config.MAX_EPOCHS,
            "patience": config.PATIENCE,
            "seed": config.SEED,
        },
        "runtime_seconds": round(time.time() - t0, 2),
    }
    (config.RESULTS_DIR / "run_info.json").write_text(
        json.dumps(run_info, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    print("\n" + "=" * 78)
    print("Held-out test metrics (threshold selected on validation, not test)")
    print("=" * 78)
    print(metrics_df.round(4).to_string(index=False))
    print("=" * 78)
    print(f"Total runtime: {run_info['runtime_seconds']:.1f} s")
    print(f"Figures: {config.FIG_DIR}")
    print(f"Metrics: {config.RESULTS_DIR / 'metrics.csv'}")


if __name__ == "__main__":
    main()
