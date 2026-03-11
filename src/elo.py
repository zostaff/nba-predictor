"""
elo.py — Adaptive ELO rating system with context-specific ratings.

Inspired by Green Code's tennis prediction model:
- Adaptive K-factor (from chess): new teams → high K, established → low K
- Context-specific ratings: Home ELO, Away ELO, Clutch ELO
  (equivalent to surface-specific ELO in tennis)
"""

import numpy as np
from .config import NBA_TEAMS, TEAM_CODES, ELO_HOME_ADVANTAGE, ELO_BASE_K


class AdaptiveELO:
    """ELO with adaptive K-factor and context-specific sub-ratings."""

    def __init__(self, home_advantage: int = ELO_HOME_ADVANTAGE):
        self.home_advantage = home_advantage
        self.ratings = {}
        self.home_ratings = {}
        self.away_ratings = {}
        self.clutch_ratings = {}
        self.games_played = {}
        self.last_game_date = {}

        for team in TEAM_CODES:
            self._init_team(team, NBA_TEAMS[team]['strength'])

    # ── private ─────────────────────────────────────────────

    def _init_team(self, team: str, strength: float = 0.5):
        base = 1500 + (strength - 0.5) * 400
        self.ratings[team] = base
        self.home_ratings[team] = base
        self.away_ratings[team] = base
        self.clutch_ratings[team] = base
        self.games_played[team] = 0
        self.last_game_date[team] = None

    def _adaptive_k(self, team: str, game_date=None) -> float:
        """K decreases as the team plays more games; rises after a long break."""
        gp = self.games_played.get(team, 0)
        k = 40 if gp < 30 else (ELO_BASE_K if gp < 100 else 16)

        if self.last_game_date.get(team) and game_date:
            days_off = (game_date - self.last_game_date[team]).days
            if days_off > 7:
                k += min(days_off / 10, 10)
        return k

    @staticmethod
    def _expected(rating_a: float, rating_b: float) -> float:
        return 1.0 / (1 + 10 ** ((rating_b - rating_a) / 400))

    # ── public API ──────────────────────────────────────────

    def predict(self, home_team: str, away_team: str) -> float:
        """Return P(home wins) including context adjustments."""
        main = self._expected(
            self.ratings[home_team] + self.home_advantage,
            self.ratings[away_team],
        )
        home_bonus = (self.home_ratings[home_team] - self.ratings[home_team]) / 400
        away_pen = (self.away_ratings[away_team] - self.ratings[away_team]) / 400
        return float(np.clip(main + home_bonus * 0.1 - away_pen * 0.1, 0.05, 0.95))

    def update(self, home_team: str, away_team: str,
               home_won: bool, margin: int, game_date=None):
        """Update all ratings after one game."""
        for t in (home_team, away_team):
            if t not in self.ratings:
                self._init_team(t)

        hr = self.ratings[home_team] + self.home_advantage
        ar = self.ratings[away_team]
        exp = self._expected(hr, ar)
        actual = 1.0 if home_won else 0.0
        mov = np.log(abs(margin) + 1) * (2.2 / (abs(hr - ar) * 0.001 + 2.2))

        k_h = self._adaptive_k(home_team, game_date)
        k_a = self._adaptive_k(away_team, game_date)

        self.ratings[home_team] += k_h * mov * (actual - exp)
        self.ratings[away_team] += k_a * mov * ((1 - actual) - (1 - exp))

        # context: home
        he = self._expected(self.home_ratings[home_team], ar)
        self.home_ratings[home_team] += (k_h * 0.5) * (actual - he)
        # context: away
        ae = self._expected(self.away_ratings[away_team], hr)
        self.away_ratings[away_team] += (k_a * 0.5) * ((1 - actual) - (1 - ae))
        # context: clutch
        if abs(margin) < 6:
            ce = self._expected(self.clutch_ratings[home_team],
                                self.clutch_ratings[away_team])
            self.clutch_ratings[home_team] += 10 * (actual - ce)
            self.clutch_ratings[away_team] -= 10 * (actual - ce)

        for t in (home_team, away_team):
            self.games_played[t] = self.games_played.get(t, 0) + 1
            self.last_game_date[t] = game_date

    def get_features(self, home_team: str, away_team: str) -> dict:
        """Return dict of ELO-based features ready for the model."""
        return {
            'home_elo': self.ratings[home_team],
            'away_elo': self.ratings[away_team],
            'elo_diff': self.ratings[home_team] - self.ratings[away_team],
            'elo_prob': self.predict(home_team, away_team),
            'home_elo_context_diff': self.home_ratings[home_team] - self.ratings[home_team],
            'away_elo_context_diff': self.away_ratings[away_team] - self.ratings[away_team],
            'clutch_diff': self.clutch_ratings[home_team] - self.clutch_ratings[away_team],
            'home_games_played': self.games_played.get(home_team, 0),
            'away_games_played': self.games_played.get(away_team, 0),
        }

    def rankings(self) -> list[dict]:
        """Return sorted list of {team, name, rating}."""
        rows = [
            {'team': t, 'name': NBA_TEAMS[t]['name'],
             'rating': round(self.ratings[t], 1)}
            for t in TEAM_CODES
        ]
        return sorted(rows, key=lambda r: r['rating'], reverse=True)
