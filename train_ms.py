"""MindSpore training loop, early stopping and cross-validation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import mindspore as ms
from mindspore import Tensor, nn
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split

import config
import data
import evaluate
from models import MLP


def init_context() -> None:
    ms.set_context(mode=ms.PYNATIVE_MODE)
    ms.set_device("CPU")
    ms.set_deterministic(True)
    ms.set_seed(config.SEED)


def _iterate(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int,
    shuffle: bool,
    rng: np.random.Generator | None = None,
):
    n = X.shape[0]
    indices = np.arange(n)
    if shuffle:
        rng.shuffle(indices)
    for start in range(0, n, batch_size):
        batch = indices[start : start + batch_size]
        yield Tensor(X[batch], ms.float32), Tensor(y[batch], ms.float32)


def predict_logits(net: nn.Cell, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    net.set_train(False)
    chunks = []
    for start in range(0, X.shape[0], batch_size):
        xb = Tensor(X[start : start + batch_size], ms.float32)
        chunks.append(net(xb).asnumpy())
    return np.concatenate(chunks).astype(np.float64)


def predict_proba(net: nn.Cell, X: np.ndarray, batch_size: int = 512) -> np.ndarray:
    logits = predict_logits(net, X, batch_size)
    return 1.0 / (1.0 + np.exp(-logits))


def _pos_weight(y: np.ndarray) -> float:
    n_pos = float(np.sum(y == 1))
    n_neg = float(len(y) - n_pos)
    return n_neg / max(n_pos, 1.0)


def train_mlp(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    *,
    seed: int = config.SEED,
    verbose: bool = False,
) -> tuple[MLP, dict[str, list[float]], np.ndarray, dict[str, float | int]]:
    """Train the MindSpore MLP with early stopping on validation AUC.

    Returns ``(net, history, val_probabilities, info)``. The network is
    restored to the best-validation epoch before returning.
    """
    ms.set_seed(seed)
    rng = np.random.default_rng(seed)

    net = MLP(X_train.shape[1])
    pos_weight = _pos_weight(y_train)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=Tensor([pos_weight], ms.float32))
    optimizer = nn.Adam(
        net.trainable_params(),
        learning_rate=config.LEARNING_RATE,
        weight_decay=config.WEIGHT_DECAY,
    )

    def forward_fn(x: Tensor, y: Tensor) -> Tensor:
        return loss_fn(net(x), y)

    grad_fn = ms.value_and_grad(forward_fn, None, optimizer.parameters)

    history: dict[str, list[float]] = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "val_auc": [],
    }
    best_state: dict[str, np.ndarray] | None = None
    best_auc = -np.inf
    best_epoch = 0
    patience_left = config.PATIENCE

    for epoch in range(1, config.MAX_EPOCHS + 1):
        net.set_train(True)
        batch_losses = []
        for xb, yb in _iterate(X_train, y_train, config.BATCH_SIZE, True, rng):
            loss, grads = grad_fn(xb, yb)
            optimizer(grads)
            batch_losses.append(float(loss.asnumpy()))

        train_loss = float(np.mean(batch_losses))
        val_probs = predict_proba(net, X_val)
        val_loss = float(log_loss(y_val, np.clip(val_probs, 1e-7, 1 - 1e-7), labels=[0, 1]))
        val_auc = float(roc_auc_score(y_val, val_probs))

        history["epoch"].append(epoch)
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_auc"].append(val_auc)

        improved = val_auc > best_auc + 1e-5
        if improved:
            best_auc = val_auc
            best_epoch = epoch
            best_state = {
                name: param.asnumpy().copy()
                for name, param in net.parameters_dict().items()
            }
            patience_left = config.PATIENCE
        else:
            patience_left -= 1

        if verbose and (improved or epoch % 10 == 0):
            print(
                f"  epoch {epoch:3d} | train_loss={train_loss:.4f} "
                f"| val_loss={val_loss:.4f} | val_auc={val_auc:.4f}"
                + (" *" if improved else "")
            )

        if patience_left <= 0:
            if verbose:
                print(f"  early stopping at epoch {epoch}; best epoch={best_epoch}")
            break

    if best_state is not None:
        for name, param in net.parameters_dict().items():
            param.set_data(Tensor(best_state[name]))

    val_probs = predict_proba(net, X_val)
    info = {
        "best_epoch": int(best_epoch),
        "best_val_auc": float(best_auc),
        "pos_weight": float(pos_weight),
        "epochs_ran": int(history["epoch"][-1]) if history["epoch"] else 0,
    }
    return net, history, val_probs, info


def cross_validate(
    train_pool: pd.DataFrame,
    n_folds: int = config.N_FOLDS,
    seed: int = config.SEED,
    verbose: bool = True,
) -> pd.DataFrame:
    """Nested 5-fold CV: threshold/early stopping on an inner split,
    metrics reported on the untouched fold-validation part."""
    y = train_pool[config.TARGET].to_numpy()
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    rows: list[dict[str, float | int]] = []

    for fold, (tr_idx, va_idx) in enumerate(skf.split(train_pool, y), start=1):
        fold_train = train_pool.iloc[tr_idx].reset_index(drop=True)
        fold_val = train_pool.iloc[va_idx].reset_index(drop=True)

        inner_train, inner_val = train_test_split(
            fold_train,
            test_size=0.2,
            stratify=fold_train[config.TARGET],
            random_state=seed + fold,
        )
        X_it, y_it, X_iv, y_iv, X_fv, y_fv, _, _ = data.fit_transform(
            inner_train.reset_index(drop=True),
            inner_val.reset_index(drop=True),
            fold_val.reset_index(drop=True),
        )

        net, _, val_probs, info = train_mlp(
            X_it, y_it, X_iv, y_iv, seed=seed + fold, verbose=False
        )
        threshold, _ = evaluate.find_best_threshold(y_iv, val_probs)
        fold_probs = predict_proba(net, X_fv)
        metrics = evaluate.metrics_at_threshold(y_fv, fold_probs, threshold)
        metrics["fold"] = fold
        metrics["best_epoch"] = info["best_epoch"]
        metrics["pos_weight"] = info["pos_weight"]
        rows.append(metrics)

        if verbose:
            print(
                f"  fold {fold}/{n_folds} | thr={threshold:.2f} "
                f"| F1={metrics['f1']:.4f} | AUC={metrics['roc_auc']:.4f} "
                f"| best_epoch={info['best_epoch']}"
            )

    return pd.DataFrame(rows)
