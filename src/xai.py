"""Modul Three-Domain Knowledge Extraction Framework (RF MDI, SHAP, & IF-THEN Rules)."""

from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import shap
from sklearn.tree import _tree

from src.config import (
    DOMAIN_COLORS,
    FEATURE_TO_DOMAIN,
    FIG_DIR,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    REGION_COLORS,
    REGION_LIST,
    TABLE_DIR,
)


def compute_rf_importance_and_domains(artifacts: dict) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Menghitung RF MDI feature importance lintas kawasan serta kontribusi 3 domain."""
    rf_num_imp = {}
    domain_rows = []

    for region in REGION_LIST:
        art = artifacts[region]
        rf = art["models"]["Random Forest"]
        fnames = art["feature_names"]
        imps = rf.feature_importances_ * 100.0

        rf_num_imp[region.replace("Tropical ", "")] = {
            fn: imps[i] for i, fn in enumerate(fnames) if fn in NUMERIC_FEATURES
        }

        dom_totals = {"Klinis": 0.0, "Ekologi": 0.0, "Genetika/Manajemen": 0.0}
        for fn, val in zip(fnames, imps):
            if fn in FEATURE_TO_DOMAIN:
                dom_totals[FEATURE_TO_DOMAIN[fn]] += val
            elif fn.startswith("Breed_") or fn.startswith("Management_System_"):
                dom_totals["Genetika/Manajemen"] += val

        dom_totals["Kawasan"] = region.replace("Tropical ", "")
        domain_rows.append(dom_totals)

    df_rf_imp = pd.DataFrame(rf_num_imp)
    df_rf_imp["Mean (%)"] = df_rf_imp.mean(axis=1)
    df_rf_imp["Std (%)"] = df_rf_imp.iloc[:, :4].std(axis=1)
    df_rf_imp = df_rf_imp.sort_values("Mean (%)", ascending=False)

    df_domain = pd.DataFrame(domain_rows).set_index("Kawasan")

    df_rf_imp.to_csv(TABLE_DIR / "rf_feature_importance.csv")
    df_domain.to_csv(TABLE_DIR / "domain_contribution.csv")
    return df_rf_imp, df_domain


def generate_shap_plots(artifacts: dict, max_samples: int = 1000) -> None:
    """Menghitung Mean |SHAP Value| untuk XGBoost di 4 kawasan dan menyimpan plotnya."""
    rng = np.random.default_rng(RANDOM_STATE)
    fig, axes = plt.subplots(2, 2, figsize=(17, 11))
    fig.suptitle(
        "SHAP Feature Importance — XGBoost per Kawasan Tropis (Mean |SHAP Value|)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    for ax, region in zip(axes.flatten(), REGION_LIST):
        art = artifacts[region]
        xgb_model = art["models"]["XGBoost"]
        X_test = art["X_test"]
        fnames = art["feature_names"]

        idx = rng.choice(len(X_test), size=min(max_samples, len(X_test)), replace=False)
        X_sample = X_test[idx]

        explainer = shap.TreeExplainer(xgb_model)
        shap_vals = explainer.shap_values(X_sample)
        mean_abs = np.abs(shap_vals).mean(axis=0)

        df_shap = pd.DataFrame({"Feature": fnames, "Mean_SHAP": mean_abs})
        df_shap = df_shap.sort_values("Mean_SHAP", ascending=False).head(12)

        colors = [
            DOMAIN_COLORS[FEATURE_TO_DOMAIN[fn]] if fn in FEATURE_TO_DOMAIN else DOMAIN_COLORS["Genetika/Manajemen"]
            for fn in df_shap["Feature"][::-1]
        ]
        bars = ax.barh(df_shap["Feature"][::-1], df_shap["Mean_SHAP"][::-1], color=colors, edgecolor="white")
        ax.set_title(region, fontweight="bold", color=REGION_COLORS[region])
        ax.set_xlabel("Mean |SHAP Value|")
        ax.set_xlim(0, df_shap["Mean_SHAP"].max() * 1.18)
        for bar, val in zip(bars, df_shap["Mean_SHAP"][::-1]):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height() / 2, f"{val:.4f}", va="center", fontsize=8)

    plt.tight_layout()
    plt.savefig(FIG_DIR / "shap_importance_per_region.png", bbox_inches="tight", dpi=150)
    plt.close(fig)


def _format_raw_condition(fname: str, thresh_z: float, op: str, scaler_stats: dict) -> str:
    if fname in scaler_stats:
        raw_val = thresh_z * scaler_stats[fname]["std"] + scaler_stats[fname]["mean"]
        return f"{fname} {op} {raw_val:.2f} (z={thresh_z:+.2f})"
    return f"{fname} {op} {thresh_z:+.2f}"


def extract_all_if_then_rules(
    artifacts: dict, min_conf: float = 0.55, min_support: int = 30
) -> pd.DataFrame:
    """Mengekstrak aturan IF-THEN dari Shallow Decision Tree (max_depth=4) di 4 kawasan."""
    all_rules = []

    for region in REGION_LIST:
        art = artifacts[region]
        tree_model = art["models"]["Decision Tree (Shallow)"]
        feature_names = art["feature_names"]
        scaler_stats = art["scaler_stats"]
        X_train = art["X_train"]
        y_train = art["y_train"]

        tree_ = tree_model.tree_
        leaf_ids = tree_model.apply(X_train)
        region_rules = []

        def recurse(node: int, z_conds: list, raw_conds: list) -> None:
            if tree_.feature[node] != _tree.TREE_UNDEFINED:
                fname = feature_names[tree_.feature[node]]
                thresh = float(tree_.threshold[node])
                recurse(
                    tree_.children_left[node],
                    z_conds + [f"{fname} <= {thresh:+.2f}"],
                    raw_conds + [_format_raw_condition(fname, thresh, "<=", scaler_stats)],
                )
                recurse(
                    tree_.children_right[node],
                    z_conds + [f"{fname} > {thresh:+.2f}"],
                    raw_conds + [_format_raw_condition(fname, thresh, ">", scaler_stats)],
                )
            else:
                mask = leaf_ids == node
                support = int(mask.sum())
                if support < min_support:
                    return
                pos_rate = float(y_train[mask].mean())
                pred = "SAKIT" if pos_rate >= 0.5 else "SEHAT"
                conf = pos_rate if pos_rate >= 0.5 else (1.0 - pos_rate)
                if conf >= min_conf:
                    region_rules.append({
                        "Kawasan": region,
                        "Kondisi_IF (Z-Score)": " DAN ".join(z_conds),
                        "Kondisi_IF (Satuan Asli)": " DAN ".join(raw_conds),
                        "Prediksi": pred,
                        "Confidence (%)": round(conf * 100, 2),
                        "Support": support,
                    })

        recurse(0, [], [])
        if region_rules:
            df_r = pd.DataFrame(region_rules).sort_values(["Confidence (%)", "Support"], ascending=False)
            all_rules.append(df_r)

    df_rules_all = pd.concat(all_rules, ignore_index=True)
    df_rules_all.to_csv(TABLE_DIR / "if_then_rules.csv", index=False)
    return df_rules_all


def plot_benchmark_heatmap(df_benchmark: pd.DataFrame) -> None:
    """Menyimpan visualisasi heatmap F1-Score dan AUC-ROC untuk 16 model spesialis."""
    model_order = ["Decision Tree", "Naive Bayes", "Random Forest", "XGBoost"]
    region_short = [r.replace("Tropical ", "") for r in REGION_LIST]

    df_plot = df_benchmark.copy()
    df_plot["Region_Short"] = df_plot["Kawasan"].str.replace("Tropical ", "", regex=False)

    piv_f1 = df_plot.pivot(index="Model", columns="Region_Short", values="F1-Score").reindex(
        index=model_order, columns=region_short
    )
    piv_auc = df_plot.pivot(index="Model", columns="Region_Short", values="AUC-ROC").reindex(
        index=model_order, columns=region_short
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
    fig.suptitle("Benchmark Multi-Model per Kawasan Tropis (16 Specialist Models)", fontsize=14, fontweight="bold")
    sns.heatmap(piv_f1, annot=True, fmt=".2f", cmap="YlOrRd", vmin=55, vmax=75, linewidths=0.5, ax=axes[0])
    axes[0].set_title("Heatmap F1-Score (%)", fontweight="bold")
    sns.heatmap(piv_auc, annot=True, fmt=".2f", cmap="Blues", vmin=60, vmax=80, linewidths=0.5, ax=axes[1])
    axes[1].set_title("Heatmap AUC-ROC (%)", fontweight="bold")

    plt.tight_layout()
    plt.savefig(FIG_DIR / "benchmark_heatmap_16_models.png", bbox_inches="tight", dpi=150)
    plt.close(fig)