# 🐄 Tropical Cattle Disease Early Warning System (EWS)
### Geospatial-Stratified Multi-Model Classification & 3-Domain Explainable AI

[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://www.python.org/)
[![Scikit-Learn](https://img.shields.io/badge/Scikit--Learn-1.4%2B-orange.svg)](https://scikit-learn.org/)
[![XGBoost](https://img.shields.io/badge/XGBoost-2.0%2B-green.svg)](https://xgboost.readthedocs.io/)
[![SHAP](https://img.shields.io/badge/Explainable%20AI-SHAP-red.svg)](https://shap.readthedocs.io/)
[![Streamlit](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B.svg)](https://streamlit.io/)

> **Executive Summary:** Conventional livestock disease detection in tropical regions suffers from high *False Negative* rates because global models ignore ecological, genetic, and management heterogeneity. This project implements a **Geospatial-Stratified Multi-Model EWS** across 4 tropical sub-regions (16 specialist models), boosting predictive performance from **AUC ~49% (random guess) to 73.05–74.80%** and uncovering **milk yield decline (-37%)** as a geographically invariant early warning biomarker.

---

## 📌 Problem Statement & Engineering Story

In tropical livestock farming, relying solely on visible clinical symptoms delays intervention and accelerates outbreaks. During the initial modeling iteration using 10 baseline features on a global dataset (250,000 observations), all classifiers yielded **AUC < 50%**, proving that a *one-size-fits-all* approach fails to capture regional physiological baselines.

**Key Engineering Decisions:**
1. **Geospatial Stratification:** Filtered the dataset to the `Tropical` climate zone and trained independent specialist pipelines for **4 sub-regions** (Tropical Africa, Asia, Australia/Oceania, and South America; $N = 27,824$ total).
2. **Zero Data Leakage Preprocessing:** Built isolated per-region pipelines (80:20 stratified split, `StandardScaler` fit strictly on training data, and `OneHotEncoder(handle_unknown='ignore')`). Because regional class distributions were naturally balanced (~55% Healthy / ~45% Sick), synthetic oversampling was omitted to preserve true epidemiological distributions, while tree models utilized `class_weight='balanced'`.
3. **Domain-Driven Feature Engineering:** Expanded the feature space to **14 features** across 3 analytical domains (*Clinical*, *Ecology*, and *Genetics/Management*), integrating production biomarkers (`Milk_Yield_L`, `Previous_Week_Avg_Yield`).
4. **3-Domain Explainability:** Bridged the *black-box* gap for field veterinarians using **IF-THEN Decision Tree rules**, **Random Forest MDI (validated via one-way ANOVA)**, and **XGBoost SHAP values**.

---

## 📂 Repository Structure

```text
tropical-cattle-ews/
├── data/
│   ├── raw/                                  # Original Kaggle dataset (gitignored)
│   └── processed/                            # Stratified regional splits
├── notebooks/
│   └── tropical_cattle_ews_pipeline.ipynb    # End-to-end KDD, modeling, & XAI notebook
├── src/
│   ├── __init__.py
│   ├── preprocessing.py                      # Region-specific leakage-free pipelines
│   ├── train.py                              # Training & 5-fold CV for 16 specialist models
│   ├── explainability.py                     # IF-THEN rules, RF MDI, & SHAP extraction
│   └── inference.py                          # Prediction & risk-scoring logic
├── models/                                   # Serialized regional models (.joblib)
├── app/
│   └── streamlit_app.py                      # Interactive EWS Dashboard (Single & Batch query)
├── reports/
│   ├── figures/                              # Heatmaps, SHAP plots, distribution charts
│   ├── tables/                               # Benchmark CSVs & extracted IF-THEN rules
│   └── paper_aip_manuscript.pdf              # Accompanying AIP-formatted research paper
├── requirements.txt                          # Python dependencies
├── .gitignore
└── README.md
```

---

## 📊 Benchmark Results (16 Specialist Models)

| Sub-Region | Best F1-Score Model | F1-Score (%) | Best AUC-ROC Model | AUC-ROC (%) |
| :--- | :--- | :---: | :--- | :---: |
| **Tropical Africa** | Random Forest | **66.47%** | XGBoost | **74.54%** |
| **Tropical Asia** | Decision Tree | **64.14%** | XGBoost | **73.05%** |
| **Tropical Australia/Oceania** | Random Forest | **64.66%** | XGBoost | **74.80%** |
| **Tropical South America** | Random Forest | **62.07%** | XGBoost | **73.08%** |

### Operational Deployment Trade-Off
* **Random Forest (Binary Triage Mode):** Recommended for rapid field screening where balancing precision and recall (minimizing *False Negatives*) is the primary objective.
* **XGBoost (Risk Stratification Mode):** Recommended for epidemiological surveillance and resource allocation, leveraging superior probability ranking (**AUC-ROC 73–75%**) to prioritize high-risk quartiles.
* **Naive Bayes:** Excluded from production due to critically low specificity (46–50%), which triggers excessive false alarms.

---

## 🔍 Key Explainable AI (SHAP & Rule Extraction) Insights

1. **Universal Early Warning Biomarker:** `Milk_Yield_L` ranks #1 across all four sub-regions (mean RF importance = **27.1%**, cross-regional SD = **0.95%**, ANOVA $p > 0.05$). Sick cattle exhibit an average **37% drop** in daily milk yield (6.6 L/day vs. 10.4 L/day).
2. **Actionable Universal Rule:**
   > `IF Milk_Yield <= -1.50 (Z-score) THEN SICK` *(Confidence: 96.3% in Africa, 90.4% in Australia/Oceania)*
3. **Region-Specific Risk Modulators:**
   * **Africa:** `Ambient_Temperature_C` acts as a secondary driver (*heat stress*).
   * **Asia:** Genetic tolerance plays a key role (`Breed != NDama`).
   * **Australia/Oceania:** `Respiratory_Rate` serves as a primary secondary discriminator.
   * **South America:** Co-occurrence of milk yield drop with lower ambient temperatures.

---

## 🚀 Quick Start

```bash
# 1. Clone the repository
git clone https://github.com/username/tropical-cattle-ews.git
cd tropical-cattle-ews

# 2. Create virtual environment & install dependencies
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt

# 3. Place Kaggle dataset in data/raw/global_cattle_disease_detection_dataset.csv
# 4. Run the end-to-end Jupyter Notebook
jupyter notebook notebooks/tropical_cattle_ews_pipeline.ipynb

# 5. Launch the EWS Streamlit Dashboard
streamlit run app/streamlit_app.py
```

---

## 👤 Author

**Tricahyo Diqolbu**  
Informatics Department, Universitas Muhammadiyah Malang  
📧 Email: `3c.diqolbu@gmail.com`  
📄 *Accompanying Research:* Geospatial-Stratified Multi-Model Classification for Tropical Cattle Disease EWS (AIP Conference Proceedings format).