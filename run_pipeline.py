"""Entrypoint CLI untuk menjalankan seluruh pipeline KDD Tropical Cattle Disease EWS."""

from src.config import TABLE_DIR, ensure_directories
from src.data_prep import load_and_stratify_tropical_data, summarize_class_balance
from src.train import train_regional_models
from src.xai import (
    compute_rf_importance_and_domains,
    extract_all_if_then_rules,
    generate_shap_plots,
    plot_benchmark_heatmap,
)


def main() -> None:
    ensure_directories()

    print("[1/5] Memuat & menstratifikasi dataset kawasan tropis...")
    df_tropical = load_and_stratify_tropical_data()
    df_balance = summarize_class_balance(df_tropical)
    df_balance.to_csv(TABLE_DIR / "class_balance_per_region.csv", index=False)
    print(f"      Total observasi tropis: {len(df_tropical):,}")

    print("[2/5] Melatih 16 model spesialis + Shallow Decision Tree per kawasan...")
    df_benchmark, artifacts = train_regional_models(df_tropical)
    plot_benchmark_heatmap(df_benchmark)
    print("      Benchmark selesai & artefak .joblib diekspor ke folder models/.")

    print("[3/5] Menghitung Random Forest MDI & kontribusi 3 domain analitik...")
    df_rf_imp, _ = compute_rf_importance_and_domains(artifacts)
    top_feat = df_rf_imp.index[0]
    print(f"      Top biomarker universal: {top_feat} (Mean: {df_rf_imp.loc[top_feat, 'Mean (%)']:.2f}%)")

    print("[4/5] Menghitung SHAP TreeExplainer pada XGBoost per kawasan...")
    generate_shap_plots(artifacts)

    print("[5/5] Mengekstrak aturan IF-THEN klinis (Decision Tree max_depth=4)...")
    df_rules = extract_all_if_then_rules(artifacts)
    print(f"      Total aturan IF-THEN valid: {len(df_rules)}")

    print("\nPipeline selesai! Jalankan dashboard dengan:")
    print("  streamlit run app/streamlit_app.py")


if __name__ == "__main__":
    main()