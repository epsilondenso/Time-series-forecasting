from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
#print(PROJECT_ROOT)

#DATOA PATHS
DATA_DIR = PROJECT_ROOT / "data_and_models" / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
CLEAN_DATA_DIR = DATA_DIR / "clean"
PREDICTIONS_DIR = DATA_DIR / "predictions"
METRICS_DIR = PREDICTIONS_DIR / "metrics"
#MODELS PATHS
MODELS_DIR = PROJECT_ROOT / "data_and_models" / "models"
UNIVARIATE_MODELS_DIR = MODELS_DIR / "univariate"
BIVARIATE_MODELS_DIR = MODELS_DIR / "bivariate"
MULTIVARIATE_MODELS_DIR = MODELS_DIR / "multivariate"