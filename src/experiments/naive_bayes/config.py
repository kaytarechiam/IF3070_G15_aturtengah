from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA_DIR = ROOT / "data" / "classification"
EXPERIMENTS_DIR = ROOT / "output" / "naive_bayes" / "experiments"
MIN_AUC_GAIN = 0.002
HYPERLINK_CONFIRMATION_DIR = EXPERIMENTS_DIR / "categorical_hyperlink_confirmation"
FINAL_NAIVE_BAYES_DIR = EXPERIMENTS_DIR.parent / "final"
FINAL_KDB_SUBMISSION_PATH = FINAL_NAIVE_BAYES_DIR / "submission_kdb_weighted.csv"
CONFIRMATION_FOLD_SEED = 87
FROZEN_HYPERLINK_PAIR = "domain_dengan_copyright"
BASELINE_BINS = 64
BASELINE_ALPHA = 0.01


KDB_OUTPUT_DIR = EXPERIMENTS_DIR / "categorical_kdb_comparison"
KDB_WEIGHT_PENALTY_DIR = EXPERIMENTS_DIR / "categorical_kdb_weight_penalty"
KDB_WEIGHTED_PARENTS_DIR = EXPERIMENTS_DIR / "categorical_kdb_weighted_parents"
KDB_CLEANING_DIR = EXPERIMENTS_DIR / "categorical_kdb_cleaning"
KDB_GREEDY_DIR = EXPERIMENTS_DIR / "categorical_kdb_greedy"
KDB_GRID_DIR = EXPERIMENTS_DIR / "categorical_kdb_grid"
PARENT_GRID = (1, 2)
M_ESTIMATE = 100.0
WEIGHT_PENALTY = 0.01
WEIGHT_PENALTY_GRID = (0.003, WEIGHT_PENALTY, 0.03)
REFERENCE_WEIGHT_PENALTY = 0.003
FINAL_KDB_PENALTY = 0.001
FINAL_KDB_K = 5
SELECTED_KDB_CLEANING = "pic4_with_standardization"
SELECTED_KDB_BINS = 16
GREEDY_BIN_GRID = (SELECTED_KDB_BINS, 12, 24)
GREEDY_PENALTY_GRID = (REFERENCE_WEIGHT_PENALTY, FINAL_KDB_PENALTY, 0.01)
PIC4_CLEANING_CONFIGS = {
    "pic4_no_imputation": {"impute": False, "scaling": "none"},
    "pic4_with_imputation": {"impute": True, "scaling": "none"},
    SELECTED_KDB_CLEANING: {"impute": True, "scaling": "standard"},
}
CLEANING_VARIANTS = (
    "separate_missing", "pic4_no_imputation", "median_with_indicators",
    "pic4_with_imputation", SELECTED_KDB_CLEANING,
)
MEDIAN_COLUMNS = (
    "panjang_url", "jumlah_titik", "jumlah_garis_miring", "jumlah_redirect",
    "jumlah_hyperlink", "jumlah_css_eksternal", "rasio_digit_url",
)
