"""Modul pelatihan 16 model spesialis per kawasan, evaluasi, dan ekspor artefak."""

import json
from typing import Dict, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

from src.config import (
    ALL_FEATURES,
    CATEGORICAL_FEATURES,
    MODEL_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REGION_LIST,
    TABLE_DIR,
    TEST_SIZE,
    region_to_slug,
)
from src.data_prep import build_preprocessor, get_feature_names_and_scaler_stats


def get_candidate_models() -> Dict[str, object]:
    """Mengembalikan 4 arsitektur pengklasifikasi utama per kawasan."""
    return {
        "Decision Tree": DecisionTreeClassifier(
            max_depth=8,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        ),
        "Naive Bayes": GaussianNB(var_smoothing=1e-9),
        "Random Forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=12,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
        "XGBoost": XGBClassifier(
            n_estimators=200,
            max_depth=6,
            learning_rate=0.1,
            subsample=0.8,
            eval_metric="logloss",
            n_jobs=-1,
            random_state=RANDOM_STATE,
        ),
    }


def evaluate_model(y_true: np.ndarray, y_pred: np.ndarray, y_prob: np.ndarray) -> dict:
    """Menghitung metrik evaluasi klasifikasi lengkap beserta Youden's J optimal threshold."""
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0.0
    fpr, tpr, thresholds = roc_curve(y_true, y_prob)
    youden_idx = int(np.argmax(tpr - fpr))
    opt_threshold = float(thresholds[youden_idx])
    f1_opt = f1_score(y_true, (y_prob >= opt_threshold).astype(int))

    return {
        "Accuracy": accuracy_score(y_true, y_pred) * 100,
        "Precision": precision_score(y_true, y_pred) * 100,
        "Recall": recall_score(y_true, y_pred) * 100,
        "F1-Score": f1_score(y_true, y_pred) * 100,
        "F1-Opt (Youden)": f1_opt * 100,
        "AUC-ROC": roc_auc_score(y_true, y_prob) * 100,
        "AUC-PR": average_precision_score(y_true, y_prob) * 100,
        "Specificity": specificity * 100,
        "Opt_Threshold": round(opt_threshold, 4),
    }


def train_regional_models(df_tropical: pd.DataFrame) -> Tuple[pd.DataFrame, dict]:
    """Melatih 16 model spesialis + 4 Shallow Decision Tree secara independen per kawasan."""
    benchmark_records = []
    artifacts = {}
    registry = {
        "regions": REGION_LIST,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "models_exported": {},
    }

    n_num = len(NUMERIC_FEATURES)

    for region in REGION_LIST:
        sub = df_tropical[df_tropical["Tropical_Region_Category"] == region].copy()
        X = sub[ALL_FEATURES]
        y = sub["Binary_Target"].values

        X_train_raw, X_test_raw, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=RANDOM_STATE
        )

        preprocessor = build_preprocessor()
        X_train = preprocessor.fit_transform(X_train_raw)
        X_test = preprocessor.transform(X_test_raw)
        feature_names, scaler_stats = get_feature_names_and_scaler_stats(preprocessor)

        X_train_num, X_test_num = X_train[:, :n_num], X_test[:, :n_num]

        region_models = {}
        region_thresholds = {}
        for model_name, model in get_candidate_models().items():
            if model_name == "Naive Bayes":
                model.fit(X_train_num, y_train)
                y_pred = model.predict(X_test_num)
                y_prob = model.predict_proba(X_test_num)[:, 1]
            else:
                model.fit(X_train, y_train)
                y_pred = model.predict(X_test)
                y_prob = model.predict_proba(X_test)[:, 1]

            metrics = evaluate_model(y_test, y_pred, y_prob)
            metrics["Kawasan"] = region
            metrics["Model"] = model_name
            benchmark_records.append(metrics)

            region_models[model_name] = model
            region_thresholds[model_name] = metrics["Opt_Threshold"]

        dt_shallow = DecisionTreeClassifier(
            max_depth=4,
            min_samples_leaf=50,
            class_weight="balanced",
            random_state=RANDOM_STATE,
        )
        dt_shallow.fit(X_train, y_train)
        region_models["Decision Tree (Shallow)"] = dt_shallow

        slug = region_to_slug(region)
        bundle_path = MODEL_DIR / f"ews_{slug}.joblib"
        joblib.dump(
            {
                "region": region,
                "preprocessor": preprocessor,
                "feature_names": feature_names,
                "scaler_stats": scaler_stats,
                "breeds": sorted(sub["Breed"].dropna().unique().tolist()),
                "management_systems": sorted(sub["Management_System"].dropna().unique().tolist()),
                "random_forest": region_models["Random Forest"],
                "xgboost": region_models["XGBoost"],
                "optimal_thresholds": {
                    "Random Forest": region_thresholds["Random Forest"],
                    "XGBoost": region_thresholds["XGBoost"],
                },
            },
            bundle_path,
        )
        registry["models_exported"][region] = bundle_path.name

        artifacts[region] = {
            "preprocessor": preprocessor,
            "feature_names": feature_names,
            "scaler_stats": scaler_stats,
            "models": region_models,
            "thresholds": region_thresholds,
            "X_train": X_train,
            "X_test": X_test,
            "y_train": y_train,
            "y_test": y_test,
        }

    with open(MODEL_DIR / "registry.json", "w", encoding="utf-8") as f:
        json.dump(registry, f, indent=2)

    df_benchmark = pd.DataFrame(benchmark_records)[
        [
            "Kawasan",
            "Model",
            "Accuracy",
            "Precision",
            "Recall",
            "F1-Score",
            "AUC-ROC",
            "Specificity",
            "AUC-PR",
            "Opt_Threshold",
        ]
    ]
    df_benchmark.to_csv(TABLE_DIR / "benchmark_16_models.csv", index=False)
    return df_benchmark, artifacts