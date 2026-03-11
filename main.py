#!/usr/bin/env python3
"""
main.py — Run the complete NBA prediction pipeline.

Usage:
    python main.py              # full pipeline (data → features → train → backtest)
    python main.py --predict    # load saved models and predict today's games
"""

import argparse
import json
from pathlib import Path

from src.data import load_data
from src.features import build_features
from src.model import train, feature_importance
from src.betting import backtest
from src.config import FEATURE_COLS


def run_pipeline():
    print("=" * 60)
    print("  🏀 NBA PREDICTION SYSTEM")
    print("=" * 60)

    # 1 — data
    print("\n📦 Loading data …")
    games = load_data([2022, 2023, 2024])

    # 2 — features
    feat_df, elo = build_features(games)

    # 3 — train
    out = train(feat_df, save_dir='models')

    # 4 — feature importance
    split = int(len(feat_df) * 0.85)
    X_test = feat_df.iloc[split:][FEATURE_COLS].values
    fi = feature_importance(out['base_models']['gbm'], X_test)

    # 5 — backtest
    bet = backtest(out['stacked_probs'], out['y_test'])

    # 6 — ELO rankings
    rankings = elo.rankings()
    print(f"\n🏆 ELO Top 10:")
    for i, r in enumerate(rankings[:10]):
        print(f"   {i+1:2d}. {r['name']:30s} {r['rating']:.0f}")

    # 7 — save report
    report = {
        'model_results': out['results'],
        'feature_importance': [{'feature': f, 'importance': v} for f, v in fi[:15]],
        'betting': bet,
        'elo_rankings': rankings[:15],
    }
    Path('data').mkdir(exist_ok=True)
    with open('data/report.json', 'w') as f:
        json.dump(report, f, indent=2, default=str)
    print("\n💾 Report saved to data/report.json")

    # summary
    print("\n" + "=" * 60)
    print("  📋 RESULTS")
    print("=" * 60)
    for tag, m in out['results'].items():
        label = {'lr': 'Logistic Regression', 'rf': 'Random Forest',
                 'gbm': 'Gradient Boosting', 'stacked': '🔥 Stacked Ensemble'}[tag]
        print(f"  {label:<25s}  acc={m['accuracy']:.2%}  auc={m['auc_roc']:.4f}")
    print("=" * 60)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--predict', action='store_true', help='predict mode (coming soon)')
    args = parser.parse_args()
    run_pipeline()
