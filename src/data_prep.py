"""Modul akuisisi data, filtrasi zona tropis, stratifikasi kawasan, dan preprocessing."""

from pathlib import Path
from typing import Tuple

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_RAW_PATH,
    NUMERIC_FEATURES,
    REGION_LIST,
)


def categorize_tropical_region(region: str) -> str:
    """Memetakan atribut Region ke salah satu dari 4 sub-kawasan tropis."""
    r = str(region).lower()
    if "africa" in r:
        return "Tropical Africa"
    if "america" in r or "latin" in r:
        return "Tropical South America"
    if "asia" in r:
        return "Tropical Asia"
    if "australia" in r or "oceania" in r:
        return "Tropical Australia/Oceania"
    return "Other"


def load_and_stratify_tropical_data(data_path: Path = DATA_RAW_PATH) -> pd.DataFrame:
    """Memuat dataset global, memfilter zona tropis, dan membinarisasi target."""
    if not Path(data_path).exists():
        raise FileNotFoundError(
            f"Dataset tidak ditemukan di {data_path}. "
            "Unduh 'Cattle Health and Feeding Data' dari Kaggle lalu simpan di data/raw/."
        )

    df_raw = pd.read_csv(data_path)
    df_tropical = df_raw[df_raw["Climate_Zone"].str.lower() == "tropical"].copy()
    df_tropical["Tropical_Region_Category"] = df_tropical["Region"].apply(categorize_tropical_region)
    df_tropical = df_tropical[df_tropical["Tropical_Region_Category"] != "Other"].copy()
    df_tropical["Binary_Target"] = (df_tropical["Disease_Status"] != "Healthy").astype(int)
    return df_tropical


def summarize_class_balance(df_tropical: pd.DataFrame) -> pd.DataFrame:
    """Menghitung distribusi jumlah sampel dan rasio Sehat vs Sakit per sub-kawasan."""
    rows = []
    total_all = len(df_tropical)
    for region in REGION_LIST:
        sub = df_tropical[df_tropical["Tropical_Region_Category"] == region]
        n_total = len(sub)
        n_sehat = int((sub["Binary_Target"] == 0).sum())
        n_sakit = int((sub["Binary_Target"] == 1).sum())
        rows.append({
            "Kawasan": region,
            "Sehat (0)": n_sehat,
            "Sakit (1)": n_sakit,
            "Total": n_total,
            "Proporsi Kawasan (%)": round(n_total / total_all * 100, 2),
            "% Sehat": round(n_sehat / n_total * 100, 2),
            "% Sakit": round(n_sakit / n_total * 100, 2),
        })
    return pd.DataFrame(rows)


def build_preprocessor() -> ColumnTransformer:
    """Membangun pipeline prapemrosesan independen (Z-score + One-Hot Encoding)."""
    return ColumnTransformer(
        transformers=[
            ("num", StandardScaler(), NUMERIC_FEATURES),
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORICAL_FEATURES),
        ],
        remainder="drop",
    )


def get_feature_names_and_scaler_stats(preprocessor: ColumnTransformer) -> Tuple[list, dict]:
    """Mengekstrak nama fitur pasca-encoding serta mean & std scaler untuk konversi balik."""
    cat_names = list(
        preprocessor.named_transformers_["cat"].get_feature_names_out(CATEGORICAL_FEATURES)
    )
    feature_names = NUMERIC_FEATURES + cat_names

    scaler = preprocessor.named_transformers_["num"]
    scaler_stats = {
        feat: {"mean": float(m), "std": float(s)}
        for feat, m, s in zip(NUMERIC_FEATURES, scaler.mean_, scaler.scale_)
    }
    return feature_names, scaler_stats

