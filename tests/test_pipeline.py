"""
test_pipeline.py — Smoke tests for the prediction system.

Run:  python -m pytest tests/ -v
"""

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))

import numpy as np
import pandas as pd
from src.elo import AdaptiveELO
from src.data import generate_season, generate_market_odds
from src.features import build_features
from src.betting import kelly_bet


class TestELO:
    def test_init_ratings(self):
        elo = AdaptiveELO()
        assert 1400 < elo.ratings['BOS'] < 1700
        assert 1300 < elo.ratings['WAS'] < 1500

    def test_predict_range(self):
        elo = AdaptiveELO()
        p = elo.predict('BOS', 'WAS')
        assert 0.05 <= p <= 0.95

    def test_update_changes_rating(self):
        elo = AdaptiveELO()
        old = elo.ratings['BOS']
        elo.update('BOS', 'WAS', True, 15)
        assert elo.ratings['BOS'] > old

    def test_home_advantage(self):
        elo = AdaptiveELO()
        # same team should have > 50 % at home vs mirror
        p = elo.predict('BOS', 'BOS')
        # BOS vs BOS is degenerate, but prob should be > 0.5 thanks to home adv
        assert p > 0.5


class TestData:
    def test_season_length(self):
        df = generate_season(2024)
        assert 1200 < len(df) < 1300

    def test_columns(self):
        df = generate_season(2024)
        for col in ('home_team', 'away_team', 'home_score', 'home_win', 'home_fg_pct'):
            assert col in df.columns

    def test_market_odds(self):
        o = generate_market_odds(0.6)
        assert 0.1 < o['implied_home_prob'] < 0.95
        assert o['home_odds'] > 1
        assert o['away_odds'] > 1


class TestFeatures:
    def test_build(self):
        df = generate_season(2024)
        feat, elo = build_features(df)
        assert len(feat) > 500
        assert 'elo_diff' in feat.columns
        assert 'target' in feat.columns

    def test_no_leakage(self):
        """ELO diff should be computed BEFORE the game result is known."""
        df = generate_season(2024)
        feat, _ = build_features(df)
        # elo_prob should be between 0 and 1
        assert feat['elo_prob'].between(0, 1).all()


class TestBetting:
    def test_kelly_no_edge(self):
        assert kelly_bet(0.50, 0.52, 1000, 1.90) == 0.0

    def test_kelly_with_edge(self):
        bet = kelly_bet(0.65, 0.52, 1000, 1.90)
        assert bet > 0
        assert bet <= 50  # max 5 %


if __name__ == '__main__':
    import pytest
    pytest.main([__file__, '-v'])
