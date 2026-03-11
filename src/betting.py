"""
betting.py — Backtest betting strategies: Kelly Criterion vs flat.
"""

import numpy as np
from .config import KELLY_FRACTION, KELLY_MIN_EDGE, FLAT_BET_SIZE, FLAT_BET_THRESHOLD
from .data import generate_market_odds


def kelly_bet(predicted_prob: float, implied_prob: float,
              bankroll: float, decimal_odds: float) -> float:
    """Return optimal bet amount (0 if no edge)."""
    edge = predicted_prob - implied_prob
    if edge < KELLY_MIN_EDGE:
        return 0.0
    b = decimal_odds - 1
    f = max(0, (b * predicted_prob - (1 - predicted_prob)) / b)
    return min(bankroll * f * KELLY_FRACTION, bankroll * 0.05)


def backtest(probs: np.ndarray, actuals: np.ndarray) -> dict:
    """
    Run Kelly + flat bet backtests side by side.
    Returns dict with histories, stats for both strategies.
    """
    print("\n💰 Backtesting …")

    kelly_bank, flat_bank = 1000.0, 1000.0
    kh, fh = [1000.0], [1000.0]
    kb, fb, kw, fw = 0, 0, 0, 0

    for i in range(len(probs)):
        p, act = float(probs[i]), int(actuals[i])
        mkt = generate_market_odds(p)

        # Kelly
        if p > 0.5:
            amt = kelly_bet(p, mkt['implied_home_prob'], kelly_bank, mkt['home_odds'])
            if amt > 0:
                kb += 1
                if act == 1:
                    kelly_bank += amt * (mkt['home_odds'] - 1); kw += 1
                else:
                    kelly_bank -= amt
        elif p < 0.5:
            ap = 1 - p
            amt = kelly_bet(ap, mkt['implied_away_prob'], kelly_bank, mkt['away_odds'])
            if amt > 0:
                kb += 1
                if act == 0:
                    kelly_bank += amt * (mkt['away_odds'] - 1); kw += 1
                else:
                    kelly_bank -= amt
        kh.append(kelly_bank)

        # Flat
        if p > FLAT_BET_THRESHOLD:
            fb += 1
            if act == 1:
                flat_bank += FLAT_BET_SIZE * 0.91; fw += 1
            else:
                flat_bank -= FLAT_BET_SIZE
        elif p < 1 - FLAT_BET_THRESHOLD:
            fb += 1
            if act == 0:
                flat_bank += FLAT_BET_SIZE * 0.91; fw += 1
            else:
                flat_bank -= FLAT_BET_SIZE
        fh.append(flat_bank)

    def _summary(bets, wins, final):
        return {
            'bets': bets,
            'win_pct': round(wins / max(bets, 1) * 100, 1),
            'final': round(final, 2),
            'roi': round((final - 1000) / 1000 * 100, 1),
        }

    kelly_s = {**_summary(kb, kw, kelly_bank), 'history': kh[:200]}
    flat_s  = {**_summary(fb, fw, flat_bank),  'history': fh[:200]}

    print(f"   Kelly: {kb} bets, {kw}/{kb} wins, ${kelly_bank:.0f}  ROI {kelly_s['roi']:+.1f}%")
    print(f"   Flat:  {fb} bets, {fw}/{fb} wins, ${flat_bank:.0f}  ROI {flat_s['roi']:+.1f}%")

    return {'kelly': kelly_s, 'flat': flat_s}
