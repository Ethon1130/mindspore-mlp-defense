"""Model definitions: a MindSpore MLP and scikit-learn baselines."""
from __future__ import annotations

import mindspore as ms
from mindspore import nn, ops
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier

import config


class MLP(nn.Cell):
    """Small fully-connected network for tabular binary classification."""

    def __init__(
        self,
        input_dim: int,
        hidden_dims: tuple[int, ...] = config.HIDDEN_DIMS,
        dropout: float = config.DROPOUT,
    ) -> None:
        super().__init__()
        layers: list[nn.Cell] = []
        prev = input_dim
        for hidden in hidden_dims:
            layers.extend(
                [
                    nn.Dense(prev, hidden),
                    nn.ReLU(),
                    nn.Dropout(p=dropout),
                ]
            )
            prev = hidden
        layers.append(nn.Dense(prev, 1))
        self.network = nn.SequentialCell(layers)

    def construct(self, x: ms.Tensor) -> ms.Tensor:
        # (batch, 1) -> (batch,)
        return ops.squeeze(self.network(x), axis=-1)


def build_baselines() -> dict[str, object]:
    """Scikit-learn reference models.

    ``DummyMajority`` is not a real competitor; it demonstrates why accuracy
    is misleading on this imbalanced dataset (always predicting "no purchase"
    already gives ~84.5% accuracy but zero F1 on the positive class).
    """
    return {
        "LogisticRegression": LogisticRegression(
            max_iter=3000,
            class_weight="balanced",
            random_state=config.SEED,
        ),
        "DecisionTree": DecisionTreeClassifier(
            max_depth=6,
            min_samples_leaf=20,
            class_weight="balanced",
            random_state=config.SEED,
        ),
        "RandomForest": RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=2,
            class_weight="balanced_subsample",
            n_jobs=-1,
            random_state=config.SEED,
        ),
        "DummyMajority": DummyClassifier(strategy="most_frequent"),
    }
