import os

# ---------------------------------------------------------
# v2.0 PIPELINE CONFIGURATION (MODERN ERA TRAINING)
# ---------------------------------------------------------

DATA_YEARS = [2019, 2020, 2021, 2022, 2023, 2024, 2025, 2026]
TRAIN_YEARS = [2022, 2023, 2024, 2025]
TEST_YEARS = [2026]

ROLLING_WINDOW = 8
TARGET_COL = 'actual_total_points'

DATA_DIR = "data"
MODEL_DIR = "models"
REPORTS_DIR = "reports"
LOGS_DIR = "logs"

for directory in [DATA_DIR, MODEL_DIR, REPORTS_DIR, LOGS_DIR]:
    os.makedirs(directory, exist_ok=True)

def normalize_qb(name):
    """Normalizes QB names (e.g. 'C.J. Stroud', 'Michael Penix Jr.') to 'c.stroud', 'm.penix'."""
    if not isinstance(name, str) or not name.strip():
        return ""
    s = name.strip().replace('.', ' ')
    suffixes = {'jr', 'sr', 'ii', 'iii', 'iv', 'v'}
    parts = [p for p in s.split() if p.lower() not in suffixes]
    if len(parts) >= 2:
        return f"{parts[0][0]}.{parts[-1]}".lower()
    return parts[0].lower() if parts else ""

# ---------------------------------------------------------
# OFFICIAL 32-TEAM STARTING QUARTERBACK REGISTRY
# ---------------------------------------------------------
OFFICIAL_STARTERS = {
    'ARI': 'J.Johnson',      # Josh Johnson (Beck out Week 11)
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
    'NE':  'D.Maye',         # Drake Maye (Injured - on Bye Week 11)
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
