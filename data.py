"""Dataset download, cleaning, splitting and preprocessing."""
from __future__ import annotations

import io
import urllib.request
import zipfile
from collections.abc import Sequence
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

import config


def ensure_dataset(force: bool = False) -> Path:
    """Download the UCI dataset if it is not present locally."""
    config.RAW_DIR.mkdir(parents=True, exist_ok=True)
    if config.RAW_CSV.exists() and not force:
        return config.RAW_CSV

    print(f"[data] downloading {config.DATA_URL}")
    with urllib.request.urlopen(config.DATA_URL, timeout=120) as response:
        payload = response.read()

    with zipfile.ZipFile(io.BytesIO(payload)) as zf:
        csv_names = [n for n in zf.namelist() if n.lower().endswith(".csv")]
        if not csv_names:
            raise RuntimeError("No CSV file found inside the downloaded archive.")
        with zf.open(csv_names[0]) as fh:
            config.RAW_CSV.write_bytes(fh.read())

    print(f"[data] saved to {config.RAW_CSV}")
    return config.RAW_CSV


def load_dataset(force_download: bool = False) -> tuple[pd.DataFrame, dict]:
    """Load, de-duplicate and lightly clean the raw CSV.

    Returns the cleaned dataframe plus a small summary dictionary that is
    useful for the report / README.
    """
    ensure_dataset(force_download)
    raw = pd.read_csv(config.RAW_CSV)
    raw.columns = [str(c).strip() for c in raw.columns]
    n_raw = len(raw)
    n_dup = int(raw.duplicated().sum())

    df = raw.drop_duplicates().reset_index(drop=True)
    df[config.TARGET] = df[config.TARGET].astype(int)
    for col in config.CATEGORICAL_FEATURES:
        df[col] = df[col].astype(str)

    keep = config.NUMERIC_FEATURES + config.CATEGORICAL_FEATURES + [config.TARGET]
    df = df[keep].dropna().reset_index(drop=True)

    summary = {
        "n_raw_rows": n_raw,
        "n_duplicates_removed": n_dup,
        "n_rows": len(df),
        "n_features": len(config.NUMERIC_FEATURES) + len(config.CATEGORICAL_FEATURES),
        "n_positive": int(df[config.TARGET].sum()),
        "positive_rate": float(df[config.TARGET].mean()),
    }
    return df, summary


def split_holdout(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Stratified 64/16/20 train/validation/test split.

    The returned ``train_pool`` is train + validation (80%); it is used for
    the 5-fold cross-validation so that the test set stays untouched.
    """
    train_pool, test = train_test_split(
        df,
        test_size=config.TEST_SIZE,
        stratify=df[config.TARGET],
        random_state=config.SEED,
    )
    train, val = train_test_split(
        train_pool,
        test_size=config.VAL_RATIO,
        stratify=train_pool[config.TARGET],
        random_state=config.SEED,
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True),
        train_pool.reset_index(drop=True),
    )


def make_preprocessor(numeric_features: Sequence[str] = config.NUMERIC_FEATURES) -> ColumnTransformer:
    """Numeric features are standardised; categorical features are one-hot."""
    numeric = Pipeline([("scaler", StandardScaler())])
    categorical = Pipeline(
        [
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore",
                    sparse_output=False,
                    dtype=np.float32,
                ),
            )
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric, list(numeric_features)),
            ("cat", categorical, config.CATEGORICAL_FEATURES),
        ],
        verbose_feature_names_out=False,
    )


def _xy(frame: pd.DataFrame, preprocessor: ColumnTransformer) -> tuple[np.ndarray, np.ndarray]:
    X = preprocessor.transform(frame[preprocessor.feature_names_in_])
    X = np.asarray(X, dtype=np.float32)
    y = np.asarray(frame[config.TARGET], dtype=np.float32)
    return X, y


def fit_transform(
    train: pd.DataFrame,
    val: pd.DataFrame,
    test: Optional[pd.DataFrame] = None,
    *,
    numeric_features: Sequence[str] = config.NUMERIC_FEATURES,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray,
           Optional[np.ndarray], Optional[np.ndarray], list[str], ColumnTransformer]:
    """Fit the preprocessor on ``train`` only, then transform val/test.

    Fitting only on the training fold is what keeps validation/test free of
    preprocessing leakage.
    """
    feature_cols = list(numeric_features) + config.CATEGORICAL_FEATURES
    preprocessor = make_preprocessor(numeric_features)
    X_train = np.asarray(
        preprocessor.fit_transform(train[feature_cols]), dtype=np.float32
    )
    y_train = np.asarray(train[config.TARGET], dtype=np.float32)

    X_val, y_val = _xy(val, preprocessor)
    X_test: Optional[np.ndarray] = None
    y_test: Optional[np.ndarray] = None
    if test is not None:
        X_test, y_test = _xy(test, preprocessor)

    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]
    return X_train, y_train, X_val, y_val, X_test, y_test, feature_names, preprocessor
