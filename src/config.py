"""Konfigurasi global, path direktori, definisi fitur, dan konstanta domain."""

from pathlib import Path

RANDOM_STATE = 42
TEST_SIZE = 0.20

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_RAW_PATH = BASE_DIR / "data" / "raw" / "global_cattle_disease_detection_dataset.csv"
DATA_PROCESSED_DIR = BASE_DIR / "data" / "processed"
MODEL_DIR = BASE_DIR / "models"
FIG_DIR = BASE_DIR / "reports" / "figures"
TABLE_DIR = BASE_DIR / "reports" / "tables"

REGION_COLORS = {
    "Tropical Africa": "#E76F51",
    "Tropical Asia": "#2A9D8F",
    "Tropical Australia/Oceania": "#E9C46A",
    "Tropical South America": "#457B9D",
}
REGION_LIST = list(REGION_COLORS.keys())

NUMERIC_FEATURES = [
    "Body_Temperature_C",
    "Heart_Rate_bpm",
    "Respiratory_Rate",
    "Rumination_Time_hrs",
    "Resting_Hours",
    "Body_Condition_Score",
    "Milk_Yield_L",
    "Previous_Week_Avg_Yield",
    "Feed_Quantity_kg",
    "Water_Intake_L",
    "Ambient_Temperature_C",
    "Parity",
]
CATEGORICAL_FEATURES = ["Breed", "Management_System"]
ALL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_TO_DOMAIN = {
    "Body_Temperature_C": "Klinis",
    "Heart_Rate_bpm": "Klinis",
    "Respiratory_Rate": "Klinis",
    "Rumination_Time_hrs": "Klinis",
    "Resting_Hours": "Klinis",
    "Body_Condition_Score": "Klinis",
    "Milk_Yield_L": "Klinis",
    "Previous_Week_Avg_Yield": "Klinis",
    "Feed_Quantity_kg": "Ekologi",
    "Water_Intake_L": "Ekologi",
    "Ambient_Temperature_C": "Ekologi",
    "Parity": "Genetika/Manajemen",
    "Breed": "Genetika/Manajemen",
    "Management_System": "Genetika/Manajemen",
}

DOMAIN_COLORS = {
    "Klinis": "#E63946",
    "Ekologi": "#2A9D8F",
    "Genetika/Manajemen": "#457B9D",
}


def ensure_directories() -> None:
    """Memastikan seluruh direktori output tersedia."""
    for folder in [DATA_PROCESSED_DIR, MODEL_DIR, FIG_DIR, TABLE_DIR]:
        folder.mkdir(parents=True, exist_ok=True)


def region_to_slug(region: str) -> str:
    """Mengonversi nama kawasan menjadi slug nama file yang aman."""
    return region.lower().replace(" ", "_").replace("/", "_")