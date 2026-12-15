import time
import os
import joblib
import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple, List

from sklearn.preprocessing import RobustScaler
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.cluster import KMeans
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.metrics import (
    balanced_accuracy_score,
    f1_score,
    confusion_matrix,
)
from sklearn.feature_selection import RFE, mutual_info_classif
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

CLASS_NAMES = ["Corona", "Surface", "Internal"]
CLASS_TO_IDX = {c: i for i, c in enumerate(CLASS_NAMES)}
IDX_TO_CLASS = {i: c for i, c in enumerate(CLASS_NAMES)}
MODEL_SAVE_PATH = os.path.join("models", "active_pd_classifier.joblib")


def run_unsupervised_analysis(df: pd.DataFrame, feature_cols: List[str], seed: int = 42) -> Dict[str, Any]:
    """
    Publication I pipeline:
    Compares Linear (PCA) vs Non-Linear (t-SNE) dimensionality reduction combined with K-Means clustering.
    """
    X = df[feature_cols].values
    y_true = df["PD_Class"].map(CLASS_TO_IDX).values

    scaler = RobustScaler()
    X_scaled = scaler.fit_transform(X)

    # PCA 2D
    pca = PCA(n_components=2, random_state=seed)
    X_pca = pca.fit_transform(X_scaled)
    km_pca = KMeans(n_clusters=3, random_state=seed, n_init=10)
    pred_pca_raw = km_pca.fit_predict(X_pca)
    pred_pca = _align_cluster_labels(y_true, pred_pca_raw)

    # t-SNE 2D
    perp = min(30, max(5, len(X_scaled) // 5))
    tsne = TSNE(n_components=2, perplexity=perp, random_state=seed, init="pca", learning_rate="auto")
    X_tsne = tsne.fit_transform(X_scaled)
    km_tsne = KMeans(n_clusters=3, random_state=seed, n_init=10)
    pred_tsne_raw = km_tsne.fit_predict(X_tsne)
    pred_tsne = _align_cluster_labels(y_true, pred_tsne_raw)

    return {
        "X_pca": X_pca,
        "X_tsne": X_tsne,
        "y_true": y_true,
        "pred_pca": pred_pca,
        "pred_tsne": pred_tsne,
        "cm_pca": confusion_matrix(y_true, pred_pca, labels=[0, 1, 2]),
        "cm_tsne": confusion_matrix(y_true, pred_tsne, labels=[0, 1, 2]),
        "acc_pca": balanced_accuracy_score(y_true, pred_pca),
        "acc_tsne": balanced_accuracy_score(y_true, pred_tsne),
        "pca_var_ratio": float(np.sum(pca.explained_variance_ratio_)),
    }


def _align_cluster_labels(y_true: np.ndarray, cluster_ids: np.ndarray) -> np.ndarray:
    """Maps arbitrary K-Means cluster IDs to true class indices via majority voting."""
    mapped = np.zeros_like(cluster_ids)
    for c in np.unique(cluster_ids):
        mask = cluster_ids == c
        if np.any(mask):
            counts = np.bincount(y_true[mask], minlength=3)
            mapped[mask] = int(np.argmax(counts))
    return mapped


def select_optimal_features(
    X: np.ndarray,
    y: np.ndarray,
    feature_names: List[str],
    n_select: int = 12,
    seed: int = 42
) -> Tuple[List[int], List[str], pd.DataFrame]:
    """
    Publication VII Feature Selection pipeline:
    Combines Mutual Information relevance ranking + Recursive Feature Elimination (RFE)
    to eliminate redundant and noisy wavelet features while preserving interpretability.
    """
    mi_scores = mutual_info_classif(X, y, random_state=seed)
    estimator = RandomForestClassifier(n_estimators=80, max_depth=5, random_state=seed)
    rfe = RFE(estimator=estimator, n_features_to_select=min(n_select, len(feature_names)), step=1)
    rfe.fit(X, y)

    selected_indices = [i for i, flag in enumerate(rfe.support_) if flag]
    selected_names = [feature_names[i] for i in selected_indices]

    ranking_df = pd.DataFrame({
        "Feature": feature_names,
        "Mutual_Info": np.round(mi_scores, 4),
        "RFE_Rank": rfe.ranking_,
        "Selected": rfe.support_
    }).sort_values(by=["RFE_Rank", "Mutual_Info"], ascending=[True, False])

    return selected_indices, selected_names, ranking_df


def get_classifiers(use_tuned: bool = True, seed: int = 42) -> Dict[str, Any]:
    """
    Returns distance-based (SVM, KNN) and tree-based (RF, XGBoost) classifiers
    configured with Bayesian-optimized hyperparameters from Table 3 (p. 49).
    """
    if use_tuned:
        return {
            "XGBoost (Tuned)": XGBClassifier(
                n_estimators=150, max_depth=4, learning_rate=0.06,
                gamma=0.1, random_state=seed, eval_metric="mlogloss"
            ),
            "Random Forest (Tuned)": RandomForestClassifier(
                n_estimators=150, max_depth=5, min_samples_split=6,
                min_samples_leaf=2, class_weight="balanced", random_state=seed
            ),
            "SVM (Medium Gaussian RBF)": SVC(
                C=2.5, gamma=0.03, kernel="rbf", class_weight="balanced",
                probability=True, random_state=seed
            ),
            "KNN (Tuned Uniform)": KNeighborsClassifier(
                n_neighbors=9, weights="uniform"
            ),
        }
    else:
        return {
            "XGBoost (Default)": XGBClassifier(random_state=seed, eval_metric="mlogloss"),
            "Random Forest (Default)": RandomForestClassifier(random_state=seed),
            "SVM (Default RBF)": SVC(probability=True, random_state=seed),
            "KNN (Default k=30)": KNeighborsClassifier(n_neighbors=30, weights="distance"),
        }


def train_and_evaluate_models(
    df: pd.DataFrame,
    feature_cols: List[str],
    use_feature_selection: bool = True,
    n_selected_features: int = 12,
    use_tuned_params: bool = True,
    seed: int = 42
) -> Dict[str, Any]:
    """
    Full supervised evaluation pipeline (Publications II, III & VII):
    Computes Balanced Accuracy, Macro F1, Weighted F1, Bias, Variance,
    Training Time (s), Prediction Time (s), and Prediction Speed (obs/sec).
    """
    X_raw = df[feature_cols].values
    y = df["PD_Class"].map(CLASS_TO_IDX).values

    X_train_raw, X_test_raw, y_train, y_test = train_test_split(
        X_raw, y, test_size=0.25, stratify=y, random_state=seed
    )

    scaler = RobustScaler()
    X_train_scaled = scaler.fit_transform(X_train_raw)
    X_test_scaled = scaler.transform(X_test_raw)

    if use_feature_selection:
        sel_idx, sel_names, ranking_df = select_optimal_features(
            X_train_scaled, y_train, feature_cols, n_select=n_selected_features, seed=seed
        )
    else:
        sel_idx = list(range(len(feature_cols)))
        sel_names = list(feature_cols)
        ranking_df = pd.DataFrame({
            "Feature": feature_cols,
            "Mutual_Info": np.round(mutual_info_classif(X_train_scaled, y_train, random_state=seed), 4),
            "RFE_Rank": [1] * len(feature_cols),
            "Selected": [True] * len(feature_cols)
        })

    X_train = X_train_scaled[:, sel_idx]
    X_test = X_test_scaled[:, sel_idx]

    models = get_classifiers(use_tuned=use_tuned_params, seed=seed)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)

    metrics_rows = []
    trained_artifacts = {}
    confusion_matrices = {}

    for name, clf in models.items():
        fold_accs = []
        for tr_i, va_i in skf.split(X_train, y_train):
            clf_fold = get_classifiers(use_tuned=use_tuned_params, seed=seed)[name]
            clf_fold.fit(X_train[tr_i], y_train[tr_i])
            preds_va = clf_fold.predict(X_train[va_i])
            fold_accs.append(balanced_accuracy_score(y_train[va_i], preds_va))

        bias_est = float(max(0.0, 1.0 - np.mean(fold_accs)))
        var_est = float(np.var(fold_accs))

        t0 = time.perf_counter()
        clf.fit(X_train, y_train)
        train_time = max(1e-5, time.perf_counter() - t0)

        t1 = time.perf_counter()
        y_pred = clf.predict(X_test)
        pred_time = max(1e-6, time.perf_counter() - t1)
        pred_speed = len(X_test) / pred_time

        bal_acc = balanced_accuracy_score(y_test, y_pred)
        macro_f1 = f1_score(y_test, y_pred, average="macro")
        weighted_f1 = f1_score(y_test, y_pred, average="weighted")

        metrics_rows.append({
            "Classifier": name,
            "Balanced Accuracy": round(bal_acc, 4),
            "Macro F1": round(macro_f1, 4),
            "Weighted F1": round(weighted_f1, 4),
            "Bias": round(bias_est, 4),
            "Variance": round(var_est, 5),
            "Training Time (s)": round(train_time, 4),
            "Prediction Time (s)": round(pred_time, 5),
            "Prediction Speed (obs/s)": int(pred_speed),
        })

        confusion_matrices[name] = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        trained_artifacts[name] = clf

    metrics_df = pd.DataFrame(metrics_rows).sort_values(
        by=["Balanced Accuracy", "Prediction Speed (obs/s)"], ascending=[False, False]
    )

    best_model_name = metrics_df.iloc[0]["Classifier"]
    bundle = {
        "best_model_name": best_model_name,
        "models": trained_artifacts,
        "scaler": scaler,
        "selected_indices": sel_idx,
        "selected_features": sel_names,
        "all_features": feature_cols,
        "class_names": CLASS_NAMES,
    }

    return {
        "metrics_df": metrics_df,
        "confusion_matrices": confusion_matrices,
        "ranking_df": ranking_df,
        "bundle": bundle,
    }


def save_model_bundle(bundle: Dict[str, Any], path: str = MODEL_SAVE_PATH) -> str:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    joblib.dump(bundle, path)
    return path


def load_model_bundle(path: str = MODEL_SAVE_PATH) -> Dict[str, Any]:
    if not os.path.exists(path):
        return None
    return joblib.load(path)


def predict_from_features(
    feature_matrix: np.ndarray,
    bundle: Dict[str, Any],
    model_name: str = None
) -> Tuple[List[str], np.ndarray]:
    """Runs inference on extracted 20-D feature rows using a trained model bundle."""
    if model_name is None or model_name not in bundle["models"]:
        model_name = bundle["best_model_name"]
    clf = bundle["models"][model_name]
    X_scaled = bundle["scaler"].transform(feature_matrix)
    X_sel = X_scaled[:, bundle["selected_indices"]]
    preds_idx = clf.predict(X_sel)
    if hasattr(clf, "predict_proba"):
        probs = clf.predict_proba(X_sel)
    else:
        probs = np.eye(3)[preds_idx]
    pred_labels = [IDX_TO_CLASS[int(i)] for i in preds_idx]
    return pred_labels, probs
```[cite: 139]

Jab yeh commit ho jaye to batayein—main aapko agli file **`core/maintenance_engine.py`** ka code de deta hoon[cite: 138].
