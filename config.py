import os

# ---------------------------------------------------------
# PIPELINE CONFIGURATION
# ---------------------------------------------------------

# Timeframes
DATA_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
TRAIN_YEARS = [2019, 2020, 2021, 2022, 2023]
TEST_YEARS = [2024, 2025, 2026]

# Rolling window for features (e.g., trailing 8 games)
ROLLING_WINDOW = 8

# Target variable
TARGET_COL = 'actual_total_points'

# Directory Setup
DATA_DIR = "data"
MODEL_DIR = "models"
REPORTS_DIR = "reports"
LOGS_DIR = "logs"

# Ensure directories exist
for directory in [DATA_DIR, MODEL_DIR, REPORTS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)
