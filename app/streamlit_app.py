"""Interactive Early Warning System (EWS) Dashboard — Colorblind-Friendly UI/UX."""

import sys
from pathlib import Path

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.append(str(ROOT_DIR))

from src.config import ALL_FEATURES, MODEL_DIR, REGION_LIST, TABLE_DIR, region_to_slug

# Okabe-Ito Colorblind-Safe Palette
CB_BLUE = "#0072B2"       # Sehat / Risiko Rendah / Menurunkan Risiko
CB_ORANGE = "#E69F00"     # Risiko Sedang
CB_VERMILION = "#D55E00"  # Waspada / Risiko Tinggi / Meningkatkan Risiko
CB_SLATE = "#334155"

FEATURE_LABELS = {
    "Body_Temperature_C": "Suhu Tubuh (°C)",
    "Heart_Rate_bpm": "Detak Jantung (bpm)",
    "Respiratory_Rate": "Laju Respirasi",
    "Rumination_Time_hrs": "Durasi Ruminasi (jam)",
    "Resting_Hours": "Durasi Istirahat (jam)",
    "Body_Condition_Score": "Skor Kondisi Tubuh (BCS)",
    "Milk_Yield_L": "Produksi Susu (L)",
    "Previous_Week_Avg_Yield": "Rata-rata Susu Minggu Lalu (L)",
    "Feed_Quantity_kg": "Asupan Pakan (kg)",
    "Water_Intake_L": "Asupan Air (L)",
    "Ambient_Temperature_C": "Suhu Lingkungan (°C)",
    "Parity": "Jumlah Laktasi (Paritas)",
}

st.set_page_config(
    page_title="Tropical Cattle Disease EWS",
    page_icon="🐄",
    layout="wide",
)

# Custom CSS untuk kontras tinggi & layout bersih
st.markdown(
    f"""
    <style>
    .block-container {{
        padding-top: 2rem;
        padding-bottom: 2rem;
    }}
    .status-banner {{
        border-radius: 8px;
        padding: 1rem 1.25rem;
        margin-top: 1rem;
        margin-bottom: 1rem;
        border-left: 8px solid;
        background-color: #FFFFFF;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.08);
    }}
    .status-title {{
        font-size: 1.15rem;
        font-weight: 700;
        margin: 0;
    }}
    .status-desc {{
        font-size: 0.92rem;
        color: {CB_SLATE};
        margin-top: 0.25rem;
        margin-bottom: 0;
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_region_bundle(region: str) -> dict:
    """Memuat artefak model spesialis untuk sub-kawasan terpilih."""
    slug = region_to_slug(region)
    bundle_path = MODEL_DIR / f"ews_{slug}.joblib"
    if not bundle_path.exists():
        return {}
    return joblib.load(bundle_path)


def format_feature_label(raw_name: str) -> str:
    """Mengubah nama fitur mentah menjadi label klinis yang rapi."""
    if raw_name in FEATURE_LABELS:
        return FEATURE_LABELS[raw_name]
    if raw_name.startswith("Breed_"):
        return f"Ras: {raw_name.replace('Breed_', '').replace('_', ' ')}"
    if raw_name.startswith("Management_System_"):
        return f"Manajemen: {raw_name.replace('Management_System_', '').replace('_', ' ')}"
    return raw_name.replace("_", " ")


def get_risk_profile(prob: float) -> dict:
    """Mengembalikan profil risiko ramah buta warna (warna + simbol + label + saran)."""
    if prob >= 0.70:
        return {
            "tier": "RISIKO TINGGI",
            "symbol": "■",
            "color": CB_VERMILION,
            "action": "Segera lakukan isolasi ternak dan pemeriksaan klinis oleh dokter hewan.",
        }
    if prob >= 0.45:
        return {
            "tier": "RISIKO SEDANG",
            "symbol": "▲",
            "color": CB_ORANGE,
            "action": "Pantau ketat produksi susu dan suhu tubuh dalam 24 jam ke depan.",
        }
    return {
        "tier": "RISIKO RENDAH",
        "symbol": "✓",
        "color": CB_BLUE,
        "action": "Kondisi ternak terpantau stabil. Lanjutkan pemantauan rutin.",
    }


def render_local_shap_chart(df_local_shap: pd.DataFrame) -> None:
    """Menampilkan grafik batang SHAP lokal (Okabe-Ito) dengan padding otomatis agar bebas overlap."""
    df_plot = df_local_shap.iloc[::-1].copy()
    labels = [format_feature_label(f) for f in df_plot["Fitur"]]
    values = df_plot["SHAP_Impact"].values
    colors = [CB_VERMILION if val > 0 else CB_BLUE for val in values]

    fig, ax = plt.subplots(figsize=(7.5, 3.6))
    bars = ax.barh(
        labels,
        values,
        color=colors,
        edgecolor="#0F172A",
        linewidth=0.6,
        height=0.58,
    )
    ax.axvline(0, color="#0F172A", linewidth=1.1)

    # Padding dinamis kiri & kanan (28%) agar angka tidak pernah menabrak sumbu-Y
    min_val, max_val = min(values.min(), 0), max(values.max(), 0)
    span = max(max_val - min_val, 0.1)
    pad = span * 0.28
    ax.set_xlim(min_val - pad, max_val + pad)

    offset = span * 0.03
    for bar, val in zip(bars, values):
        x_pos = val + offset if val >= 0 else val - offset
        ha = "left" if val >= 0 else "right"
        ax.text(
            x_pos,
            bar.get_y() + bar.get_height() / 2,
            f"{val:+.3f}",
            va="center",
            ha=ha,
            fontsize=9,
            fontweight="bold",
            color="#0F172A",
        )

    ax.set_title("Top 5 Faktor Pendorong Prediksi (SHAP Lokal)", fontsize=11.5, fontweight="bold", pad=12)
    ax.set_xlabel(
        "Kontribusi SHAP  |  Biru (✓): Menurunkan Risiko   •   Oranye-Merah (■): Meningkatkan Risiko",
        fontsize=8.5,
        labelpad=8,
    )
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(axis="x", linestyle="--", alpha=0.35)
    ax.set_axisbelow(True)

    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)


def main() -> None:
    st.title("🐄 Tropical Cattle Disease Early Warning System (EWS)")
    st.caption(
        "Geospatial-Stratified Multi-Model Classification • "
        "Random Forest (Triase Biner) & XGBoost (Stratifikasi Risiko + SHAP)"
    )

    with st.sidebar:
        st.header("Konfigurasi EWS")
        selected_region = st.selectbox("Sub-Kawasan Tropis", REGION_LIST)
        selected_mode = st.radio(
            "Mode Operasional Model",
            options=[
                "Random Forest — Triase Biner",
                "XGBoost — Stratifikasi Risiko + SHAP",
            ],
        )
        model_key = "random_forest" if "Random Forest" in selected_mode else "xgboost"
        model_label = "Random Forest" if model_key == "random_forest" else "XGBoost"

        use_opt_thresh = st.checkbox(
            "Gunakan Cut-Off Optimal (Youden's J)",
            value=True,
            help="Menggunakan ambang batas probabilitas optimal berdasarkan kurva ROC per kawasan.",
        )

        st.divider()
        st.markdown(
            """
            **Panduan Operasional:**
            - **Random Forest:** Skrining cepat biner (*Sakit* vs *Sehat*) untuk menekan *false negative*.
            - **XGBoost:** Pemeringkatan probabilitas risiko & penjelasan lokal SHAP.

            **Legenda Risiko (Aksesibel):**
            - `✓` **Risiko Rendah** (< 45%)
            - `▲` **Risiko Sedang** (45% – 69%)
            - `■` **Risiko Tinggi** (≥ 70%)
            """
        )

    bundle = load_region_bundle(selected_region)
    if not bundle:
        st.error(
            f"Artefak model untuk **{selected_region}** belum ditemukan di `{MODEL_DIR}`. "
            "Jalankan `python run_pipeline.py` terlebih dahulu."
        )
        st.stop()

    preprocessor = bundle["preprocessor"]
    model = bundle[model_key]
    feature_names = bundle["feature_names"]
    threshold = bundle["optimal_thresholds"][model_label] if use_opt_thresh else 0.50

    tab_single, tab_batch, tab_insights = st.tabs(
        ["🔍 Prediksi Individual", "📂 Skrining Massal (CSV)", "📊 Benchmark & Aturan IF-THEN"]
    )

    # ==========================================================================
    # TAB 1: SINGLE-QUERY PREDICTION
    # ==========================================================================
    with tab_single:
        st.subheader(f"Prediksi Individual — {selected_region} ({model_label})")

        with st.form("single_query_form", border=True):
            c1, c2, c3 = st.columns(3, gap="large")

            with c1:
                st.markdown("##### 1. Klinis & Produksi")
                milk_yield = st.number_input(
                    "Produksi Susu Hari Ini (L/hari)", 0.0, 50.0, 8.5, 0.1,
                    help="Biomarker utama EWS. Penurunan drastis mengindikasikan infeksi dini.",
                )
                prev_yield = st.number_input(
                    "Rata-rata Susu Minggu Lalu (L/hari)", 0.0, 50.0, 10.2, 0.1,
                    help="Baseline produksi susu 7 hari terakhir.",
                )
                body_temp = st.number_input(
                    "Suhu Tubuh (°C)", 35.0, 43.0, 38.8, 0.1,
                    help="Rentang normal sapi dewasa: 38.0 – 39.3 °C.",
                )
                heart_rate = st.number_input("Detak Jantung (bpm)", 30.0, 140.0, 72.0, 1.0)
                resp_rate = st.number_input("Laju Respirasi (napas/menit)", 10.0, 100.0, 30.0, 1.0)

            with c2:
                st.markdown("##### 2. Perilaku & Kondisi Tubuh")
                rumination = st.number_input("Durasi Ruminasi (jam/hari)", 0.0, 15.0, 7.0, 0.1)
                resting = st.number_input("Durasi Istirahat (jam/hari)", 0.0, 20.0, 10.0, 0.1)
                bcs = st.number_input(
                    "Body Condition Score (1–5)", 1.0, 5.0, 3.0, 0.1,
                    help="Skala 1 (sangat kurus) hingga 5 (obesitas).",
                )
                parity = st.number_input("Paritas / Jumlah Laktasi", 0, 12, 2, 1)

            with c3:
                st.markdown("##### 3. Ekologi & Manajemen")
                feed_qty = st.number_input("Asupan Pakan (kg/hari)", 0.0, 60.0, 18.0, 0.5)
                water_intake = st.number_input("Asupan Air (L/hari)", 0.0, 150.0, 55.0, 1.0)
                ambient_temp = st.number_input("Suhu Lingkungan (°C)", 10.0, 50.0, 30.0, 0.5)
                breeds = bundle.get("breeds", ["Holstein-Friesian", "NDama", "Fleckvieh"])
                mgmt_systems = bundle.get("management_systems", ["Intensive", "Semi-Intensive", "Extensive"])
                breed = st.selectbox("Ras Sapi (Breed)", breeds)
                mgmt = st.selectbox("Sistem Manajemen", mgmt_systems)

            submitted = st.form_submit_button("Jalankan Prediksi EWS", type="primary", width="stretch")

        if submitted:
            input_df = pd.DataFrame([{
                "Body_Temperature_C": body_temp,
                "Heart_Rate_bpm": heart_rate,
                "Respiratory_Rate": resp_rate,
                "Rumination_Time_hrs": rumination,
                "Resting_Hours": resting,
                "Body_Condition_Score": bcs,
                "Milk_Yield_L": milk_yield,
                "Previous_Week_Avg_Yield": prev_yield,
                "Feed_Quantity_kg": feed_qty,
                "Water_Intake_L": water_intake,
                "Ambient_Temperature_C": ambient_temp,
                "Parity": parity,
                "Breed": breed,
                "Management_System": mgmt,
            }])

            X_proc = preprocessor.transform(input_df)
            prob_sick = float(model.predict_proba(X_proc)[0, 1])
            is_sick = prob_sick >= threshold
            risk = get_risk_profile(prob_sick)

            status_text = "■ WASPADA — TERINDIKASI SAKIT" if is_sick else "✓ KONDISI TERPANTAU SEHAT"
            banner_color = CB_VERMILION if is_sick else CB_BLUE

            st.markdown(
                f"""
                <div class="status-banner" style="border-left-color: {banner_color};">
                    <p class="status-title" style="color: {banner_color};">{status_text}</p>
                    <p class="status-desc"><strong>Rekomendasi:</strong> {risk['action']}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

            m1, m2, m3 = st.columns(3)
            m1.metric("Probabilitas Penyakit", f"{prob_sick * 100:.2f}%")
            m2.metric("Ambang Batas (Cut-Off)", f"{threshold * 100:.2f}%")
            m3.metric("Tingkat Risiko", f"{risk['symbol']} {risk['tier']}")

            if model_key == "xgboost":
                st.divider()
                explainer = shap.TreeExplainer(model)
                sv = explainer.shap_values(X_proc)[0]
                df_local_shap = (
                    pd.DataFrame({"Fitur": feature_names, "SHAP_Impact": sv})
                    .assign(Abs_Impact=lambda d: d["SHAP_Impact"].abs())
                    .sort_values("Abs_Impact", ascending=False)
                    .head(5)
                )
                df_local_shap["Arah Pengaruh"] = np.where(
                    df_local_shap["SHAP_Impact"] > 0,
                    "■ Meningkatkan Risiko",
                    "✓ Menurunkan Risiko",
                )

                col_chart, col_tbl = st.columns([1.3, 1], gap="medium")
                with col_chart:
                    render_local_shap_chart(df_local_shap)
                with col_tbl:
                    st.markdown("##### Rincian Nilai SHAP")
                    df_tbl = df_local_shap.copy()
                    df_tbl["Fitur"] = df_tbl["Fitur"].apply(format_feature_label)
                    df_tbl = df_tbl.rename(columns={"SHAP_Impact": "Nilai SHAP"})
                    st.dataframe(
                        df_tbl[["Fitur", "Nilai SHAP", "Arah Pengaruh"]].round(4),
                        width="stretch",
                        hide_index=True,
                    )

    # ==========================================================================
    # TAB 2: BATCH-QUERY SCREENING
    # ==========================================================================
    with tab_batch:
        st.subheader(f"Skrining Massal (Batch CSV) — {selected_region}")
        st.caption(f"Kolom wajib dalam CSV: {', '.join(ALL_FEATURES)}")
        uploaded_file = st.file_uploader("Unggah Dataset Ternak (.csv)", type=["csv"])

        if uploaded_file is not None:
            df_batch = pd.read_csv(uploaded_file)
            missing_cols = [c for c in ALL_FEATURES if c not in df_batch.columns]
            if missing_cols:
                st.error(f"Kolom wajib berikut tidak ditemukan: {missing_cols}")
            else:
                X_batch = preprocessor.transform(df_batch[ALL_FEATURES])
                probs = model.predict_proba(X_batch)[:, 1]
                preds = np.where(probs >= threshold, "■ SAKIT", "✓ SEHAT")
                tiers = [f"{get_risk_profile(p)['symbol']} {get_risk_profile(p)['tier']}" for p in probs]

                df_out = df_batch.copy()
                df_out["EWS_Probability"] = np.round(probs, 4)
                df_out["EWS_Prediction"] = preds
                df_out["Risk_Tier"] = tiers

                n_sick = int((probs >= threshold).sum())
                b1, b2, b3 = st.columns(3)
                b1.metric("Total Ternak Diproses", f"{len(df_out):,}")
                b2.metric("Terdeteksi Waspada (■)", f"{n_sick:,}")
                b3.metric("Prevalensi Terprediksi", f"{n_sick / len(df_out) * 100:.1f}%")

                st.dataframe(df_out.head(50), width="stretch")
                st.download_button(
                    label="Unduh Hasil Skrining EWS (.csv)",
                    data=df_out.to_csv(index=False).encode("utf-8"),
                    file_name=f"ews_batch_predictions_{region_to_slug(selected_region)}.csv",
                    mime="text/csv",
                    type="primary",
                )

    # ==========================================================================
    # TAB 3: BENCHMARK & XAI RULES
    # ==========================================================================
    with tab_insights:
        st.subheader("Benchmark 16 Model Spesialis & Aturan Pengetahuan IF-THEN")
        bench_path = TABLE_DIR / "benchmark_16_models.csv"
        rules_path = TABLE_DIR / "if_then_rules.csv"

        if bench_path.exists():
            st.markdown("#### Evaluasi Benchmark per Kawasan")
            st.dataframe(pd.read_csv(bench_path).round(2), width="stretch", hide_index=True)
        else:
            st.warning("Tabel benchmark belum tersedia. Jalankan `python run_pipeline.py`.")

        if rules_path.exists():
            st.markdown(f"#### Aturan Klinis IF-THEN ({selected_region})")
            df_rules = pd.read_csv(rules_path)
            df_reg_rules = df_rules[df_rules["Kawasan"] == selected_region]
            st.dataframe(df_reg_rules, width="stretch", hide_index=True)


if __name__ == "__main__":
    main()