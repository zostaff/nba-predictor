"""
config.py — All constants, team data, feature lists, and hyperparameters.
"""

# ── NBA Teams ───────────────────────────────────────────────

NBA_TEAMS = {
    'BOS': {'name': 'Boston Celtics', 'strength': 0.72, 'off_rating': 118.5, 'def_rating': 109.2},
    'OKC': {'name': 'Oklahoma City Thunder', 'strength': 0.70, 'off_rating': 117.8, 'def_rating': 109.5},
    'CLE': {'name': 'Cleveland Cavaliers', 'strength': 0.68, 'off_rating': 116.2, 'def_rating': 108.8},
    'NYK': {'name': 'New York Knicks', 'strength': 0.65, 'off_rating': 115.5, 'def_rating': 110.1},
    'DEN': {'name': 'Denver Nuggets', 'strength': 0.64, 'off_rating': 115.8, 'def_rating': 111.3},
    'MIL': {'name': 'Milwaukee Bucks', 'strength': 0.63, 'off_rating': 116.0, 'def_rating': 111.8},
    'MIN': {'name': 'Minnesota Timberwolves', 'strength': 0.62, 'off_rating': 113.5, 'def_rating': 108.5},
    'DAL': {'name': 'Dallas Mavericks', 'strength': 0.61, 'off_rating': 116.8, 'def_rating': 112.5},
    'PHX': {'name': 'Phoenix Suns', 'strength': 0.59, 'off_rating': 115.2, 'def_rating': 112.0},
    'LAC': {'name': 'LA Clippers', 'strength': 0.58, 'off_rating': 114.0, 'def_rating': 111.5},
    'IND': {'name': 'Indiana Pacers', 'strength': 0.57, 'off_rating': 117.2, 'def_rating': 114.0},
    'MIA': {'name': 'Miami Heat', 'strength': 0.56, 'off_rating': 112.5, 'def_rating': 110.5},
    'PHI': {'name': 'Philadelphia 76ers', 'strength': 0.55, 'off_rating': 113.8, 'def_rating': 111.8},
    'LAL': {'name': 'Los Angeles Lakers', 'strength': 0.55, 'off_rating': 114.5, 'def_rating': 112.2},
    'SAC': {'name': 'Sacramento Kings', 'strength': 0.54, 'off_rating': 115.5, 'def_rating': 113.5},
    'NOP': {'name': 'New Orleans Pelicans', 'strength': 0.52, 'off_rating': 113.2, 'def_rating': 112.8},
    'GSW': {'name': 'Golden State Warriors', 'strength': 0.51, 'off_rating': 114.8, 'def_rating': 114.0},
    'ORL': {'name': 'Orlando Magic', 'strength': 0.50, 'off_rating': 110.5, 'def_rating': 108.8},
    'CHI': {'name': 'Chicago Bulls', 'strength': 0.47, 'off_rating': 112.0, 'def_rating': 113.5},
    'ATL': {'name': 'Atlanta Hawks', 'strength': 0.46, 'off_rating': 114.5, 'def_rating': 115.5},
    'HOU': {'name': 'Houston Rockets', 'strength': 0.45, 'off_rating': 112.8, 'def_rating': 114.2},
    'TOR': {'name': 'Toronto Raptors', 'strength': 0.44, 'off_rating': 111.5, 'def_rating': 114.0},
    'BKN': {'name': 'Brooklyn Nets', 'strength': 0.40, 'off_rating': 111.0, 'def_rating': 115.5},
    'MEM': {'name': 'Memphis Grizzlies', 'strength': 0.42, 'off_rating': 112.2, 'def_rating': 114.8},
    'SAS': {'name': 'San Antonio Spurs', 'strength': 0.38, 'off_rating': 110.8, 'def_rating': 116.0},
    'POR': {'name': 'Portland Trail Blazers', 'strength': 0.36, 'off_rating': 109.5, 'def_rating': 115.8},
    'CHA': {'name': 'Charlotte Hornets', 'strength': 0.35, 'off_rating': 108.5, 'def_rating': 115.2},
    'UTA': {'name': 'Utah Jazz', 'strength': 0.34, 'off_rating': 110.0, 'def_rating': 116.5},
    'DET': {'name': 'Detroit Pistons', 'strength': 0.32, 'off_rating': 108.0, 'def_rating': 116.0},
    'WAS': {'name': 'Washington Wizards', 'strength': 0.28, 'off_rating': 107.5, 'def_rating': 117.5},
}

TEAM_CODES = list(NBA_TEAMS.keys())

# ── Feature columns used by models ─────────────────────────

FEATURE_COLS = [
    # ELO / Glicko
    'elo_diff', 'elo_prob',
    'home_elo_context_diff', 'away_elo_context_diff', 'clutch_diff',
    # Rolling stats — home
    'home_r_win_rate', 'home_r_margin', 'home_r_fg_pct', 'home_r_fg3_pct',
    'home_r_reb', 'home_r_ast', 'home_r_tov',
    # Rolling stats — away
    'away_r_win_rate', 'away_r_margin', 'away_r_fg_pct', 'away_r_fg3_pct',
    'away_r_reb', 'away_r_ast', 'away_r_tov',
    # Differentials
    'win_rate_diff', 'margin_diff', 'fg_pct_diff', 'reb_diff', 'ast_diff', 'tov_diff',
    # Momentum / trend
    'home_exp_streak', 'away_exp_streak',
    'home_trend_margin', 'away_trend_margin',
    'home_consistency', 'away_consistency',
    'home_form_vs_base', 'away_form_vs_base',
    # Fatigue
    'home_b2b', 'away_b2b', 'b2b_advantage',
    # Market
    'implied_home_prob',
]

# ── Model hyper-parameters ──────────────────────────────────

HYPERPARAMS = {
    'logistic_regression': {'max_iter': 1000, 'C': 0.5},
    'random_forest': {'n_estimators': 200, 'max_depth': 8, 'min_samples_leaf': 10},
    'gradient_boosting': {'n_estimators': 200, 'max_depth': 4, 'learning_rate': 0.05},
}

# ── ELO settings ────────────────────────────────────────────

ELO_HOME_ADVANTAGE = 80
ELO_BASE_K = 24

# ── Betting settings ────────────────────────────────────────

KELLY_FRACTION = 0.25
KELLY_MIN_EDGE = 0.03
FLAT_BET_SIZE = 10
FLAT_BET_THRESHOLD = 0.58
BOOKMAKER_VIG = 0.04

# ── Data settings ───────────────────────────────────────────

ROLLING_WINDOW_SHORT = 10
ROLLING_WINDOW_LONG = 30
TRAIN_SPLIT = 0.70
VAL_SPLIT = 0.85   # 70-85% = validation, 85-100% = test
RANDOM_SEED = 42
