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

# ---------------------------------------------------------
# OFFICIAL 32-TEAM STARTING QUARTERBACK REGISTRY
# ---------------------------------------------------------
OFFICIAL_STARTERS = {
    'ARI': 'C.Beck',         # Carson Beck
    'ATL': 'M.Penix',        # Michael Penix Jr.
    'BAL': 'J.Brissett',     # Jacoby Brissett
    'BUF': 'J.Allen',        # Josh Allen
    'CAR': 'B.Young',        # Bryce Young
    'CHI': 'C.Williams',     # Caleb Williams
    'CIN': 'J.Burrow',       # Joe Burrow
    'CLE': 'D.Watson',       # Deshaun Watson
    'DAL': 'D.Prescott',     # Dak Prescott
    'DEN': 'B.Nix',          # Bo Nix
    'DET': 'J.Goff',         # Jared Goff
    'GB':  'J.Love',         # Jordan Love
    'HOU': 'C.Stroud',       # C.J. Stroud
    'IND': 'D.Jones',        # Daniel Jones
    'JAX': 'T.Lawrence',     # Trevor Lawrence
    'KC':  'P.Mahomes',      # Patrick Mahomes
    'LV':  'F.Mendoza',      # Fernando Mendoza
    'LAC': 'J.Herbert',      # Justin Herbert
    'LA':  'M.Stafford',     # Matthew Stafford
    'LAR': 'M.Stafford',
    'MIA': 'K.McCord',       # Kyle McCord
    'MIN': 'K.Cousins',      # Kirk Cousins
    'NE':  'D.Maye',         # Drake Maye
    'NO':  'T.Shough',       # Tyler Shough
    'NYG': 'J.McCarthy',     # J.J. McCarthy
    'NYJ': 'G.Smith',        # Geno Smith
    'PHI': 'J.Milton',       # Joe Milton
    'PIT': 'A.Rodgers',      # Aaron Rodgers
    'SF':  'B.Purdy',        # Brock Purdy
    'SEA': 'D.Lock',         # Drew Lock
    'TB':  'B.Mayfield',     # Baker Mayfield
    'TEN': 'C.Ward',         # Cam Ward
    'WAS': 'J.Daniels'       # Jayden Daniels
}
