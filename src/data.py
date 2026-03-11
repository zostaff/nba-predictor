"""
data.py — Generate synthetic NBA data or load real data.

Replace generate_season_data() with real NBA API calls to switch
from simulation to production.  Install: pip install nba_api
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta

from .config import NBA_TEAMS, TEAM_CODES, RANDOM_SEED, BOOKMAKER_VIG

np.random.seed(RANDOM_SEED)


# ── synthetic data ──────────────────────────────────────────

def _simulate_game(home: str, away: str, home_b2b=False, away_b2b=False) -> dict:
    h, a = NBA_TEAMS[home], NBA_TEAMS[away]
    prob = np.clip(
        0.5 + (h['strength'] - a['strength'])
        + 0.035
        + (-0.03 if home_b2b else 0)
        - (-0.03 if away_b2b else 0)
        + np.random.normal(0, 0.08),
        0.05, 0.95,
    )
    home_wins = np.random.random() < prob
    pace = np.random.normal(100, 3)
    hs = int(pace * (h['off_rating'] + (100 - a['def_rating'])) / 200 + np.random.normal(0, 4))
    aws = int(pace * (a['off_rating'] + (100 - h['def_rating'])) / 200 + np.random.normal(0, 4))
    if home_wins and hs <= aws:
        hs = aws + np.random.randint(1, 8)
    elif not home_wins and aws <= hs:
        aws = hs + np.random.randint(1, 8)

    def _box():
        fg_pct = round(np.clip(np.random.normal(0.465, 0.025), 0.38, 0.55), 3)
        fg3_pct = round(np.clip(np.random.normal(0.36, 0.035), 0.25, 0.48), 3)
        return {
            'fg_pct': fg_pct, 'fg3_pct': fg3_pct,
            'reb': int(np.random.normal(44, 4)),
            'ast': int(np.random.normal(25, 4)),
            'tov': int(np.random.normal(14, 3)),
        }

    hb, ab = _box(), _box()
    return {
        'home_score': hs, 'away_score': aws, 'home_win': int(home_wins),
        **{f'home_{k}': v for k, v in hb.items()},
        **{f'away_{k}': v for k, v in ab.items()},
    }


def generate_season(year: int) -> pd.DataFrame:
    """Generate one full synthetic NBA season (~1230 games)."""
    start = datetime(year, 10, 22)
    total = (len(TEAM_CODES) * 82) // 2
    last = {}
    rows = []
    for i in range(total):
        home = np.random.choice(TEAM_CODES)
        away = np.random.choice([t for t in TEAM_CODES if t != home])
        date = start + timedelta(days=int(i * 180 / total))
        hb2b = home in last and (date - last[home]).days <= 1
        ab2b = away in last and (date - last[away]).days <= 1
        sim = _simulate_game(home, away, hb2b, ab2b)
        rows.append({
            'game_id': f'NBA{1000+i}_{year}',
            'date': date, 'home_team': home, 'away_team': away,
            'home_b2b': int(hb2b), 'away_b2b': int(ab2b), **sim,
        })
        last[home] = date
        last[away] = date
    return pd.DataFrame(rows)


def load_data(seasons: list[int] | None = None) -> pd.DataFrame:
    """
    Load game data.  Currently generates synthetic data.
    Replace this body with real NBA API / CSV loading.
    """
    seasons = seasons or [2022, 2023, 2024]
    frames = []
    for y in seasons:
        print(f"  Generating {y}-{y+1} season …")
        frames.append(generate_season(y))
    df = pd.concat(frames, ignore_index=True).sort_values('date').reset_index(drop=True)
    print(f"  Total games: {len(df)}")
    return df


# ── market odds simulation ──────────────────────────────────

def generate_market_odds(true_prob: float, vig: float = BOOKMAKER_VIG) -> dict:
    noise = np.random.normal(0, 0.015)
    mp = np.clip(true_prob + noise, 0.05, 0.95)
    ih = np.clip(mp + vig / 2, 0.1, 0.95)
    ia = np.clip((1 - mp) + vig / 2, 0.1, 0.95)
    return {
        'implied_home_prob': ih,
        'implied_away_prob': ia,
        'home_odds': round(1 / ih, 2),
        'away_odds': round(1 / ia, 2),
    }
