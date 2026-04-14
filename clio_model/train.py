from __future__ import annotations

import os
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from clio_model.paths import repo_root


def _feature_columns(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = ["edad", "antiguedad_meses"]
    categorical = ["modalidad_codigo", "region_codigo"]
    for c in numeric + categorical:
        if c not in df.columns:
            raise KeyError(f"Expected column {c!r} in training frame")
    return numeric, categorical


def build_pipeline(df: pd.DataFrame) -> Pipeline:
    numeric, categorical = _feature_columns(df)
    pre = ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    return Pipeline(
        steps=[
            ("prep", pre),
            ("model", LogisticRegression(max_iter=200, random_state=42)),
        ]
    )


def train_baseline(df: pd.DataFrame, target_col: str = "requiere_revision") -> dict[str, Any]:
    """Train a small baseline; placeholder for real form-filling models."""
    if target_col not in df.columns:
        raise KeyError(f"Missing target column {target_col!r}")

    X = df.drop(columns=[target_col])
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    pipe = build_pipeline(X_train)
    pipe.fit(X_train, y_train)
    preds = pipe.predict(X_test)

    metrics = {
        "accuracy": float(accuracy_score(y_test, preds)),
        "report": classification_report(y_test, preds, zero_division=0),
    }
    return {"pipeline": pipe, "metrics": metrics}


def default_artifacts_dir() -> Path:
    if os.environ.get("KAGGLE_KERNEL_RUN_TYPE"):
        out = Path("/kaggle/working") / "clio_outputs"
        out.mkdir(parents=True, exist_ok=True)
        return out
    root = repo_root()
    out = root / "outputs"
    out.mkdir(parents=True, exist_ok=True)
    return out


def save_pipeline(pipe: Pipeline, path: Path | None = None) -> Path:
    path = path or (default_artifacts_dir() / "baseline_logreg.joblib")
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(pipe, path)
    return path
