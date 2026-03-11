"""
features.py — Build the feature matrix from raw games.

Two levels of features:
  • Rolling stats   (short window = 10, long window = 30)
  • Momentum / trend (exponentially weighted streaks, form vs baseline)
"""

import numpy as np
import pandas as pd

from .config import ROLLING_WINDOW_SHORT, ROLLING_WINDOW_LONG, FEATURE_COLS
from .elo import AdaptiveELO
from .data import generate_market_odds


# ── helpers ─────────────────────────────────────────────────

def _extract_team_stats(games: pd.DataFrame, team: str) -> dict | None:
    """Aggregate box-score stats for *team* across supplied games."""
    if len(games) < 3:
        return None
    wins, margins, fgs, fg3s, rebs, asts, tovs = [], [], [], [], [], [], []
    for _, g in games.iterrows():
        is_home = g['home_team'] == team
        wins.append(g['home_win'] if is_home else 1 - g['home_win'])
        margins.append(
            (g['home_score'] - g['away_score']) if is_home
            else (g['away_score'] - g['home_score'])
        )
        pfx = 'home_' if is_home else 'away_'
        fgs.append(g[f'{pfx}fg_pct'])
        fg3s.append(g[f'{pfx}fg3_pct'])
        rebs.append(g[f'{pfx}reb'])
        asts.append(g[f'{pfx}ast'])
        tovs.append(g[f'{pfx}tov'])
    return {
        'win_rate': np.mean(wins), 'margin': np.mean(margins),
        'fg_pct': np.mean(fgs), 'fg3_pct': np.mean(fg3s),
        'reb': np.mean(rebs), 'ast': np.mean(asts), 'tov': np.mean(tovs),
        'margin_std': np.std(margins) if len(margins) > 1 else 10.0,
    }


def _team_games_before(df: pd.DataFrame, team: str, date, n: int):
    mask = ((df['home_team'] == team) | (df['away_team'] == team)) & (df['date'] < date)
    return df.loc[mask].tail(n)


# ── momentum / trend features ──────────────────────────────

def _momentum(games: pd.DataFrame, team: str) -> dict | None:
    if len(games) < 5:
        return None
    stats_recent = _extract_team_stats(games, team)
    if stats_recent is None:
        return None

    # Trend (split recent games in half)
    half = len(games) // 2
    first = _extract_team_stats(games.head(half), team)
    second = _extract_team_stats(games.tail(half), team)
    if first and second:
        trend_margin = second['margin'] - first['margin']
        trend_win = second['win_rate'] - first['win_rate']
    else:
        trend_margin = trend_win = 0.0

    # Exponential streak
    streak = 0.0
    for i, (_, g) in enumerate(games.iloc[::-1].iterrows()):
        if i >= 8:
            break
        w = g['home_win'] if g['home_team'] == team else 1 - g['home_win']
        streak += (2 * w - 1) * (0.85 ** i)

    return {
        'exp_streak': streak,
        'trend_margin': trend_margin,
        'trend_win': trend_win,
        'consistency': 1.0 / (stats_recent['margin_std'] + 1),
    }


# ── main builder ────────────────────────────────────────────

def build_features(games_df: pd.DataFrame) -> tuple[pd.DataFrame, AdaptiveELO]:
    """
    Walk through games chronologically, compute features for each game,
    then update ELO.  Returns (features_df, elo_system).
    """
    print("⚙️  Building features …")
    elo = AdaptiveELO()
    rows, targets = [], []

    for _, game in games_df.iterrows():
        home, away, date = game['home_team'], game['away_team'], game['date']

        # elo features (pre-game)
        ef = elo.get_features(home, away)

        # rolling stats
        h_short = _team_games_before(games_df, home, date, ROLLING_WINDOW_SHORT)
        a_short = _team_games_before(games_df, away, date, ROLLING_WINDOW_SHORT)
        h_long  = _team_games_before(games_df, home, date, ROLLING_WINDOW_LONG)
        a_long  = _team_games_before(games_df, away, date, ROLLING_WINDOW_LONG)

        hs = _extract_team_stats(h_short, home)
        as_ = _extract_team_stats(a_short, away)
        hl = _extract_team_stats(h_long, home)
        al = _extract_team_stats(a_long, away)

        # momentum
        hm = _momentum(h_short, home)
        am = _momentum(a_short, away)

        if any(x is None for x in (hs, as_, hm, am)):
            margin = game['home_score'] - game['away_score']
            elo.update(home, away, bool(game['home_win']), margin, date)
            continue

        hl = hl or hs
        al = al or as_

        # market odds
        mkt = generate_market_odds(ef['elo_prob'])

        row = {
            'game_id': game['game_id'], 'date': date,
            'home_team': home, 'away_team': away,
            # elo
            'elo_diff': ef['elo_diff'], 'elo_prob': ef['elo_prob'],
            'home_elo_context_diff': ef['home_elo_context_diff'],
            'away_elo_context_diff': ef['away_elo_context_diff'],
            'clutch_diff': ef['clutch_diff'],
            # home rolling
            'home_r_win_rate': hs['win_rate'], 'home_r_margin': hs['margin'],
            'home_r_fg_pct': hs['fg_pct'], 'home_r_fg3_pct': hs['fg3_pct'],
            'home_r_reb': hs['reb'], 'home_r_ast': hs['ast'], 'home_r_tov': hs['tov'],
            # away rolling
            'away_r_win_rate': as_['win_rate'], 'away_r_margin': as_['margin'],
            'away_r_fg_pct': as_['fg_pct'], 'away_r_fg3_pct': as_['fg3_pct'],
            'away_r_reb': as_['reb'], 'away_r_ast': as_['ast'], 'away_r_tov': as_['tov'],
            # diffs
            'win_rate_diff': hs['win_rate'] - as_['win_rate'],
            'margin_diff': hs['margin'] - as_['margin'],
            'fg_pct_diff': hs['fg_pct'] - as_['fg_pct'],
            'reb_diff': hs['reb'] - as_['reb'],
            'ast_diff': hs['ast'] - as_['ast'],
            'tov_diff': hs['tov'] - as_['tov'],
            # momentum
            'home_exp_streak': hm['exp_streak'], 'away_exp_streak': am['exp_streak'],
            'home_trend_margin': hm['trend_margin'], 'away_trend_margin': am['trend_margin'],
            'home_consistency': hm['consistency'], 'away_consistency': am['consistency'],
            'home_form_vs_base': hs['margin'] - hl['margin'],
            'away_form_vs_base': as_['margin'] - al['margin'],
            # fatigue
            'home_b2b': game['home_b2b'], 'away_b2b': game['away_b2b'],
            'b2b_advantage': game['away_b2b'] - game['home_b2b'],
            # market
            'implied_home_prob': mkt['implied_home_prob'],
            'home_odds': mkt['home_odds'], 'away_odds': mkt['away_odds'],
        }
        rows.append(row)
        targets.append(game['home_win'])

        margin = game['home_score'] - game['away_score']
        elo.update(home, away, bool(game['home_win']), margin, date)

    feat_df = pd.DataFrame(rows)
    feat_df['target'] = targets
    print(f"   ✅ {len(feat_df)} rows, {len(FEATURE_COLS)} features")
    return feat_df, elo
