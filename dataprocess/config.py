from pathlib import Path

# =====================================================
# PROJECT ROOT
# =====================================================

PROJECT_ROOT = Path(__file__).resolve().parent.parent


# =====================================================
# DATA
# =====================================================

DATA_DIR = PROJECT_ROOT / "data"

RAW_DIR = DATA_DIR / "raw"
RAW_DATA = RAW_DIR / "CDC Diabetes Dataset.csv"

PROCESSED_DIR = DATA_DIR / "processed"

RAW_DIR.mkdir(parents=True, exist_ok=True)
PROCESSED_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# PROCESSED SUBDIRS
# =====================================================

SUPERVISED_DIR = PROCESSED_DIR / "supervised"
CLUSTER_DIR = PROCESSED_DIR / "clustering"

SUPERVISED_DIR.mkdir(parents=True, exist_ok=True)
CLUSTER_DIR.mkdir(parents=True, exist_ok=True)

SUPERVISED_DATA = SUPERVISED_DIR / "diabetes_supervised.parquet"
CLUSTER_DATA = CLUSTER_DIR / "diabetes_clustering.parquet"


# =====================================================
#  EDA REPORTS（dataprocess）
# =====================================================

EDA_REPORTS_DIR = PROJECT_ROOT / "dataprocess" / "reports"

RAW_REPORTS_DIR = EDA_REPORTS_DIR / "raw"
POST_REPORTS_DIR = EDA_REPORTS_DIR / "post_clean"

EDA_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
RAW_REPORTS_DIR.mkdir(parents=True, exist_ok=True)
POST_REPORTS_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
#  CLUSTER VISUALIZATION（
# =====================================================

CLUSTER_VIS_DIR = PROJECT_ROOT / "clustering" / "visualization"

CLUSTER_PLOTS_DIR = CLUSTER_VIS_DIR / "plots"
CLUSTER_TABLES_DIR = CLUSTER_VIS_DIR / "tables"

CLUSTER_VIS_DIR.mkdir(parents=True, exist_ok=True)
CLUSTER_PLOTS_DIR.mkdir(parents=True, exist_ok=True)
CLUSTER_TABLES_DIR.mkdir(parents=True, exist_ok=True)


# =====================================================
# RANDOM
# =====================================================

RANDOM_STATE = 42


# =====================================================
# TARGET
# =====================================================

TARGET = "Diabetes_012"
