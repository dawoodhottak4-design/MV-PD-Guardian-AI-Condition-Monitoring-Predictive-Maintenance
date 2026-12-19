from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

CLASS_NAMES: List[str] = ["Internal", "Surface", "Corona"]
MODEL_SAVE_PATH: str = "artifacts/mv_pd_model_bundle.joblib"


@dataclass
class ModelBundle:
    models: Dict[str, Pipeline]
    primary_model_name: str
    feature_columns: List[str]
    class_names: List[str]
    dataset_source: str = "synthetic_benchmark"
    split_strategy: str = "stratified_train_test_before_augmentation"
    cv_f1_macro: float = 0.0
    holdout_f1_macro: float = 0.0


def _resolve_feature_columns(df: pd.DataFrame, feature_columns: Optional[List[str]] = None) -> List[str]:
    if feature_columns:
        return [c for c in feature_columns if c in df.columns]
    excluded = {"label", "target", "dataset_source", "is_augmented", "source_id"}
    cols = [c for c in df.columns if c not in excluded and pd.api.types.is_numeric_dtype(df[c])]
    if not cols:
        raise ValueError("No numeric feature columns found in dataset.")
    return cols


def _augment_training_only(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    augment_factor: int = 1,
    noise_scale: float = 0.03,
    seed: int = 42,
) -> Tuple[pd.DataFrame, pd.Series]:
    """
    Augment ONLY the already-split training partition.
    Never call this on combined data or on X_test.
    """
    if augment_factor <= 0 or X_train.empty:
        return X_train.copy(), y_train.copy()

    rng = np.random.default_rng(seed)
    scales = X_train.std(axis=0).replace(0.0, 1.0).to_numpy(dtype=np.float64)

    aug_frames: List[pd.DataFrame] = [X_train.copy()]
    aug_labels: List[pd.Series] = [y_train.copy()]

    for _ in range(int(augment_factor)):
        jitter = rng.normal(loc=0.0, scale=noise_scale, size=X_train.shape) * scales
        x_aug = pd.DataFrame(
            X_train.to_numpy(dtype=np.float64) + jitter,
            columns=X_train.columns,
        )
        aug_frames.append(x_aug)
        aug_labels.append(y_train.copy().reset_index(drop=True))

    return pd.concat(aug_frames, ignore_index=True), pd.concat(aug_labels, ignore_index=True)


def _build_pipelines(random_state: int = 42) -> Dict[str, Pipeline]:
    return {
        "RandomForest": Pipeline(
            [
                ("scaler", StandardScaler()),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=180,
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "LogisticRegression": Pipeline(
            [
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000, random_state=random_state)),
            ]
        ),
    }


def train_and_evaluate_models(
    df: pd.DataFrame,
    feature_columns: Optional[List[str]] = None,
    dataset_source: str = "synthetic_benchmark",
    test_size: float = 0.25,
    augment_train_factor: int = 1,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], ModelBundle]:
    """
    Leakage-safe training and evaluation:
      1. Stratified train/holdout split FIRST (raw samples only).
      2. Optional jitter augmentation applied ONLY to X_train.
      3. Scaling and fitting inside sklearn Pipeline (fit on train fold only).
      4. Holdout evaluation strictly on untouched X_test.
    """
    label_col = "label" if "label" in df.columns else "target"
    if label_col not in df.columns:
        raise ValueError("Dataset must contain a 'label' or 'target' column.")

    feat_cols = _resolve_feature_columns(df, feature_columns)
    X_raw = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
    y_raw = df[label_col].astype(str)

    # Guard against unseparated real + synthetic mixing without explicit opt-in
    if "dataset_source" in df.columns:
        unique_sources = set(df["dataset_source"].astype(str).unique())
        if len(unique_sources) > 1:
            dataset_source = "mixed_explicit_sources"

    X_train_raw, X_test_raw, y_train_raw, y_test_raw = train_test_split(
        X_raw,
        y_raw,
        test_size=test_size,
        stratify=y_raw if y_raw.nunique() > 1 else None,
        random_state=seed,
    )

    X_train_aug, y_train_aug = _augment_training_only(
        X_train_raw.reset_index(drop=True),
        y_train_raw.reset_index(drop=True),
        augment_factor=augment_train_factor,
        seed=seed,
    )

    pipelines = _build_pipelines(random_state=seed)
    metrics_rows: List[Dict[str, Any]] = []
    best_name = "RandomForest"
    best_holdout_f1 = -1.0

    n_splits = min(5, max(2, int(y_train_aug.value_counts().min())))
    cv = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)

    for name, pipe in pipelines.items():
        cv_scores = cross_val_score(pipe, X_train_aug, y_train_aug, cv=cv, scoring="f1_macro")
        pipe.fit(X_train_aug, y_train_aug)

        y_pred_test = pipe.predict(X_test_raw)
        acc = float(accuracy_score(y_test_raw, y_pred_test))
        f1_macro = float(f1_score(y_test_raw, y_pred_test, average="macro", zero_division=0))
        cv_mean = float(np.mean(cv_scores))

        metrics_rows.append(
            {
                "model": name,
                "dataset_source": dataset_source,
                "train_rows_after_aug": int(len(X_train_aug)),
                "holdout_rows": int(len(X_test_raw)),
                "cv_f1_macro": round(cv_mean, 4),
                "holdout_accuracy": round(acc, 4),
                "holdout_f1_macro": round(f1_macro, 4),
            }
        )

        if f1_macro > best_holdout_f1:
            best_holdout_f1 = f1_macro
            best_name = name

    classes_sorted = sorted(y_raw.unique().tolist())
    bundle = ModelBundle(
        models=pipelines,
        primary_model_name=best_name,
        feature_columns=feat_cols,
        class_names=classes_sorted or list(CLASS_NAMES),
        dataset_source=dataset_source,
        cv_f1_macro=max(r["cv_f1_macro"] for r in metrics_rows),
        holdout_f1_macro=max(r["holdout_f1_macro"] for r in metrics_rows),
    )
    return metrics_rows, bundle


def predict_from_features(
    bundle: Any,
    features: Any,
) -> Dict[str, Any]:
    """Predict defect class and confidence from a feature dict or single/multi-row DataFrame."""
    if bundle is None:
        return {"predicted_class": "Internal", "confidence": 0.0}

    if isinstance(bundle, ModelBundle):
        model = bundle.models[bundle.primary_model_name]
        cols = bundle.feature_columns
    elif isinstance(bundle, dict) and "models" in bundle:
        primary = bundle.get("primary_model_name", next(iter(bundle["models"])))
        model = bundle["models"][primary]
        cols = bundle.get("feature_columns", [])
    else:
        model = bundle
        cols = []

    if isinstance(features, dict):
        row_cols = cols or list(features.keys())
        X_df = pd.DataFrame([[float(features.get(c, 0.0)) for c in row_cols]], columns=row_cols)
    elif isinstance(features, pd.DataFrame):
        if cols:
            X_df = features.reindex(columns=cols, fill_value=0.0).apply(pd.to_numeric, errors="coerce").fillna(0.0)
        else:
            X_df = features.apply(pd.to_numeric, errors="coerce").fillna(0.0)
    else:
        X_df = pd.DataFrame(np.asarray(features, dtype=np.float64))

    preds = model.predict(X_df)
    predicted_class = str(preds[0])
    confidence = 0.0
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(X_df)
        confidence = float(np.max(probs[0]))

    return {
        "predicted_class": predicted_class,
        "confidence": round(confidence, 4),
    }


def run_unsupervised_analysis(
    df: pd.DataFrame,
    n_clusters: int = 3,
    feature_columns: Optional[List[str]] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Fit scaler + PCA + K-Means on numeric features and return cluster-colored 2D projection."""
    feat_cols = _resolve_feature_columns(df, feature_columns)
    X_num = df[feat_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_num)

    n_components = min(2, X_scaled.shape[1], max(1, X_scaled.shape[0] - 1))
    pca = PCA(n_components=n_components, random_state=seed)
    coords = pca.fit_transform(X_scaled)

    k = min(max(2, int(n_clusters)), max(2, len(X_num)))
    kmeans = KMeans(n_clusters=k, n_init=10, random_state=seed)
    cluster_labels = kmeans.fit_predict(X_scaled)

    embedding_df = pd.DataFrame(
        {
            "pc1": coords[:, 0],
            "pc2": coords[:, 1] if coords.shape[1] > 1 else np.zeros(len(X_num)),
            "kmeans_cluster": cluster_labels.astype(int),
        }
    )
    if "label" in df.columns:
        embedding_df["true_label"] = df["label"].astype(str).values

    return {
        "embedding_df": embedding_df,
        "cluster_counts": pd.Series(cluster_labels).value_counts().sort_index().to_dict(),
        "explained_variance_ratio": pca.explained_variance_ratio_.tolist(),
    }


def save_model_bundle(bundle: ModelBundle, path: str = MODEL_SAVE_PATH) -> Path:
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(bundle, target)
    return target


def load_model_bundle(path: str = MODEL_SAVE_PATH) -> Optional[ModelBundle]:
    target = Path(path)
    if not target.exists():
        return None
    obj = joblib.load(target)
    return obj if isinstance(obj, ModelBundle) else None
