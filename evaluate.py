"""Metrics, threshold selection and figures."""
from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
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

import config


def setup_style() -> None:
    sns.set_theme(style="whitegrid", context="notebook")
    plt.rcParams.update(
        {
            "figure.dpi": 140,
            "savefig.dpi": 150,
            "axes.titleweight": "bold",
            "axes.labelsize": 11,
            "axes.titlesize": 12,
        }
    )


def find_best_threshold(y_true: np.ndarray, probs: np.ndarray) -> tuple[float, float]:
    """Pick the probability threshold that maximises F1 on a validation set."""
    thresholds = np.linspace(0.05, 0.95, 181)
    best_t, best_score = 0.5, -1.0
    for t in thresholds:
        pred = (probs >= t).astype(int)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_score + 1e-12:
            best_t, best_score = float(t), float(score)
    if best_score <= 0:
        return 0.5, float(best_score)
    return best_t, best_score


def metrics_at_threshold(
    y_true: np.ndarray, probs: np.ndarray, threshold: float
) -> dict[str, float | int]:
    pred = (probs >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, pred, labels=[0, 1]).ravel()
    return {
        "threshold": float(threshold),
        "accuracy": float(accuracy_score(y_true, pred)),
        "precision": float(precision_score(y_true, pred, zero_division=0)),
        "recall": float(recall_score(y_true, pred, zero_division=0)),
        "f1": float(f1_score(y_true, pred, zero_division=0)),
        "f1_at_0.5": float(f1_score(y_true, (probs >= 0.5).astype(int), zero_division=0)),
        "roc_auc": float(roc_auc_score(y_true, probs)),
        "pr_auc": float(average_precision_score(y_true, probs)),
        "tn": int(tn),
        "fp": int(fp),
        "fn": int(fn),
        "tp": int(tp),
        "predicted_positive_rate": float(pred.mean()),
    }


def _save(fig: plt.Figure, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)


def plot_class_distribution(df: pd.DataFrame, path: Path) -> None:
    counts = df[config.TARGET].value_counts().sort_index()
    labels = ["No purchase (0)", "Purchase (1)"]
    fig, ax = plt.subplots(figsize=(6, 4.5))
    sns.barplot(
        x=labels,
        y=counts.values,
        hue=labels,
        palette=["#4C72B0", "#DD8452"],
        legend=False,
        ax=ax,
    )
    for i, value in enumerate(counts.values):
        ax.text(
            i,
            value,
            f"{value:,} ({value / len(df):.1%})",
            ha="center",
            va="bottom",
            fontsize=10,
        )
    ax.set_ylabel("Sessions")
    ax.set_xlabel("")
    ax.set_title("Class distribution: purchase vs no purchase")
    ax.set_ylim(0, counts.max() * 1.15)
    _save(fig, path)


def plot_correlation_heatmap(df: pd.DataFrame, path: Path) -> None:
    corr = df[config.NUMERIC_FEATURES].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(
        corr,
        mask=mask,
        annot=True,
        fmt=".2f",
        cmap="RdBu_r",
        center=0,
        square=True,
        linewidths=0.5,
        cbar_kws={"shrink": 0.8},
        ax=ax,
    )
    ax.set_title("Correlation between numeric features")
    _save(fig, path)


def plot_model_comparison(metrics_df: pd.DataFrame, path: Path) -> None:
    order = ["DummyMajority", "LogisticRegression", "DecisionTree", "RandomForest", "MindSporeMLP"]
    df = metrics_df.set_index("model")
    df.index = df.index.astype(str)
    df = df.loc[[m for m in order if m in df.index]]
    long = (
        df[["accuracy", "f1", "roc_auc", "pr_auc"]]
        .reset_index()
        .melt(id_vars="model", var_name="metric", value_name="value")
    )
    long["metric"] = long["metric"].map(
        {"accuracy": "Accuracy", "f1": "F1", "roc_auc": "ROC-AUC", "pr_auc": "PR-AUC"}
    )
    fig, ax = plt.subplots(figsize=(11, 4.8))
    sns.barplot(
        data=long,
        x="model",
        y="value",
        hue="metric",
        palette=["#8172B3", "#DD8452", "#4C72B0", "#55A868"],
        ax=ax,
    )
    for container in ax.containers:
        ax.bar_label(container, fmt="%.3f", fontsize=7.5, padding=2)
    ax.set_ylim(0, 1.15)
    ax.set_xlabel("")
    ax.set_ylabel("Score")
    ax.set_title("Model comparison on the held-out test set")
    ax.legend(title="", loc="upper left", fontsize=8, ncol=2)
    ax.tick_params(axis="x", rotation=15)
    _save(fig, path)


def plot_roc_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, (y_true, probs) in curves.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC={auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", linewidth=1, label="Chance")
    ax.set_xlabel("False positive rate")
    ax.set_ylabel("True positive rate")
    ax.set_title("ROC curves")
    ax.legend(loc="lower right", fontsize=9)
    _save(fig, path)


def plot_pr_curves(curves: dict[str, tuple[np.ndarray, np.ndarray]], path: Path) -> None:
    fig, ax = plt.subplots(figsize=(6.5, 5.5))
    for name, (y_true, probs) in curves.items():
        precision, recall, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        ax.plot(recall, precision, linewidth=2, label=f"{name} (AP={ap:.3f})")
    base = float(np.mean(next(iter(curves.values()))[0]))
    ax.axhline(base, color="k", linestyle="--", linewidth=1, label=f"Baseline ({base:.3f})")
    ax.set_xlabel("Recall")
    ax.set_ylabel("Precision")
    ax.set_title("Precision-recall curves")
    ax.legend(loc="upper right", fontsize=9)
    _save(fig, path)


def plot_confusion_matrices(
    results: dict[str, tuple[np.ndarray, np.ndarray, float]], path: Path
) -> None:
    names = list(results.keys())
    fig, axes = plt.subplots(2, 2, figsize=(9, 7.5))
    for ax, name in zip(axes.ravel(), names):
        y_true, probs, threshold = results[name]
        cm = confusion_matrix(y_true, (probs >= threshold).astype(int), labels=[0, 1])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            cbar=False,
            square=True,
            xticklabels=["No purchase", "Purchase"],
            yticklabels=["No purchase", "Purchase"],
            ax=ax,
        )
        ax.set_title(f"{name} (threshold={threshold:.2f})")
        ax.set_xlabel("Predicted")
        ax.set_ylabel("Actual")
    _save(fig, path)


def plot_threshold_curve(
    y_true: np.ndarray, probs: np.ndarray, best_threshold: float, path: Path
) -> None:
    thresholds = np.linspace(0.05, 0.95, 181)
    f1s, precisions, recalls = [], [], []
    for t in thresholds:
        pred = (probs >= t).astype(int)
        f1s.append(f1_score(y_true, pred, zero_division=0))
        precisions.append(precision_score(y_true, pred, zero_division=0))
        recalls.append(recall_score(y_true, pred, zero_division=0))
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(thresholds, f1s, label="F1", linewidth=2, color="#DD8452")
    ax.plot(thresholds, precisions, label="Precision", linewidth=1.5, color="#4C72B0")
    ax.plot(thresholds, recalls, label="Recall", linewidth=1.5, color="#55A868")
    ax.axvline(best_threshold, color="k", linestyle="--", linewidth=1,
               label=f"Selected threshold={best_threshold:.2f}")
    ax.set_xlabel("Threshold")
    ax.set_ylabel("Score")
    ax.set_title("MLP threshold sweep on the validation set")
    ax.legend(fontsize=9)
    _save(fig, path)


def plot_training_curve(history: dict[str, list[float]], path: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    axes[0].plot(history["epoch"], history["train_loss"], label="Train loss")
    axes[0].plot(history["epoch"], history["val_loss"], label="Validation loss")
    axes[0].set_xlabel("Epoch")
    axes[0].set_ylabel("BCE loss")
    axes[0].set_title("Training and validation loss")
    axes[0].legend()

    axes[1].plot(history["epoch"], history["val_auc"], color="#55A868")
    axes[1].set_xlabel("Epoch")
    axes[1].set_ylabel("Validation ROC-AUC")
    axes[1].set_title("Validation AUC")
    _save(fig, path)


def plot_rf_importance(
    rf: object, feature_names: list[str], path: Path, top_n: int = 15
) -> None:
    importances = np.asarray(getattr(rf, "feature_importances_"), dtype=float)
    order = np.argsort(importances)[-top_n:][::-1]
    labels = [feature_names[i] for i in order]
    values = importances[order]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    sns.barplot(x=values, y=labels, hue=labels, palette="viridis", legend=False, ax=ax)
    ax.set_xlabel("Gini importance")
    ax.set_ylabel("")
    ax.set_title(f"Random Forest feature importance (top {top_n})")
    _save(fig, path)
