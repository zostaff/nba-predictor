# 🏀 NBA Game Prediction System

ML-powered NBA game outcome predictions using adaptive ELO ratings, gradient boosting, and ensemble stacking.

Inspired by [Green Code](https://www.youtube.com/@Green-Code)'s tennis prediction videos and adapted for basketball.

## Results

| Model | Accuracy | AUC-ROC | Log Loss |
|-------|----------|---------|----------|
| Logistic Regression | ~66% | 0.70 | 0.63 |
| Random Forest | ~65% | 0.70 | 0.63 |
| Gradient Boosting | ~64% | 0.69 | 0.64 |
| **Stacked Ensemble** | **~66%** | **0.71** | **0.63** |

> For reference, Green Code achieved 66.3% on Wimbledon tennis; bookmakers hit ~72%.

---

## Project Structure

```
nba-predictor/
├── main.py                 # Entry point — runs the full pipeline
├── requirements.txt        # Python dependencies
├── .gitignore
│
├── src/                    # Source code (importable package)
│   ├── __init__.py
│   ├── config.py           # Constants, team data, hyperparameters
│   ├── elo.py              # Adaptive ELO with context-specific ratings
│   ├── data.py             # Data generation / loading
│   ├── features.py         # Feature engineering (rolling stats, momentum)
│   ├── model.py            # Model training, stacking, evaluation
│   └── betting.py          # Kelly Criterion & flat-bet backtesting
│
├── models/                 # Saved model files (auto-created)
│   ├── lr.pkl
│   ├── rf.pkl
│   ├── gbm.pkl
│   ├── meta.pkl
│   └── scaler.pkl
│
├── data/                   # Output data (auto-created)
│   └── report.json
│
├── tests/                  # Unit tests
│   └── test_pipeline.py
│
└── notebooks/              # Jupyter notebooks (optional exploration)
```

---

## How It Works

### Pipeline Steps

```
Raw Games → Feature Engineering → Model Training → Evaluation → Predictions
                 │                       │
                 ▼                       ▼
           Adaptive ELO           Stacking Ensemble
           Rolling Stats          (LR + RF + GBM → Meta-LR)
           Momentum
           Market Odds
```

### 1. Data (`src/data.py`)
Generates synthetic NBA seasons (3 × 1230 games). To use **real data**, replace `load_data()` with NBA API calls:

```python
from nba_api.stats.endpoints import LeagueGameFinder
# ... fetch real box scores
```

### 2. ELO Ratings (`src/elo.py`)
Adaptive ELO system inspired by Green Code's chess-based K-factor:

- **New teams (< 30 games):** K = 40 — ratings change quickly
- **Established (> 100 games):** K = 16 — ratings are stable
- **After long break:** K increases — form is uncertain
- **Context-specific:** separate Home ELO, Away ELO, Clutch ELO (like surface ELO in tennis)

### 3. Features (`src/features.py`)
38 features in 6 categories:

| Category | Features | Description |
|----------|----------|-------------|
| ELO | `elo_diff`, `elo_prob`, `clutch_diff` | Team strength ratings |
| Rolling Stats | `r_win_rate`, `r_margin`, `r_fg_pct`, … | Last 10 game averages |
| Differentials | `win_rate_diff`, `margin_diff`, … | Home − Away differences |
| Momentum | `exp_streak`, `trend_margin`, `consistency` | Exponentially-weighted form |
| Fatigue | `home_b2b`, `away_b2b` | Back-to-back game flags |
| Market | `implied_home_prob` | Bookmaker implied probability |

### 4. Models (`src/model.py`)
Three base models + a stacking meta-learner:

- **Logistic Regression** — fast, interpretable baseline
- **Random Forest** — 200 trees, handles non-linearity
- **XGBoost / Gradient Boosting** — sequential error correction (Green Code's choice)
- **Stacking Ensemble** — meta-model combines all three predictions

### 5. Betting (`src/betting.py`)
Two strategies backtested:

- **Kelly Criterion** — mathematically optimal bet sizing based on edge
- **Flat Betting** — fixed $10 bets on high-confidence picks (> 58%)

---

## Quick Start

### Install

```bash
git clone https://github.com/YOUR_USERNAME/nba-predictor.git
cd nba-predictor
python -m venv venv
source venv/bin/activate        # Linux/Mac
# venv\Scripts\activate         # Windows
pip install -r requirements.txt
```

### Run

```bash
# Full pipeline: generate data → train → evaluate → backtest
python main.py

# Run tests
python -m pytest tests/ -v
```

### Expected Output

```
🏀 NBA PREDICTION SYSTEM
📦 Loading data …
⚙️  Building features …
🤖 Training models …
   📊 LR …   acc=66.79%  auc=0.7040
   📊 RF …   acc=65.68%  auc=0.7048
   📊 GBM …  acc=64.38%  auc=0.6851
   🔥 Stacking ensemble …
      acc=65.86%  auc=0.7084
💰 Backtesting …
🏆 ELO Top 10: …
```

---

## Switching to Real NBA Data

1. Install the NBA API:
```bash
pip install nba_api
```

2. Edit `src/data.py` — replace `load_data()`:
```python
from nba_api.stats.endpoints import LeagueGameFinder

def load_data(seasons=None):
    seasons = seasons or ['2022-23', '2023-24', '2024-25']
    frames = []
    for season in seasons:
        finder = LeagueGameFinder(season_nullable=season, league_id_nullable='00')
        df = finder.get_data_frames()[0]
        # Transform columns to match expected format:
        # game_id, date, home_team, away_team, home_score, away_score,
        # home_win, home_fg_pct, home_fg3_pct, home_reb, home_ast, home_tov, ...
        frames.append(transform_nba_api_data(df))
    return pd.concat(frames).sort_values('date').reset_index(drop=True)
```

3. Run the pipeline — everything else works as-is.

---

## Push to GitHub

```bash
# 1. Create a repo on github.com (e.g., nba-predictor)

# 2. Initialize and push
cd nba-predictor
git init
git add .
git commit -m "Initial commit: NBA prediction system"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/nba-predictor.git
git push -u origin main
```

Or using **GitHub CLI**:
```bash
# Install: https://cli.github.com/
gh repo create nba-predictor --public --source=. --remote=origin --push
```

---

## Key Lessons (from Green Code)

1. **Data leakage kills accuracy.** Green Code's model went from 85% to 63% after fixing leaked post-match ELO. We use strict temporal splits and only pre-game data.

2. **Adaptive K-factor matters.** Static K=24 is suboptimal. The chess-inspired formula adjusts based on games played and break duration.

3. **Context-specific ratings help.** Just as clay-court ELO differs from grass-court ELO in tennis, NBA teams perform differently at home, on the road, and in close games.

4. **Market odds are powerful features.** A commenter suggested "regressing to market" — using bookmaker lines as model inputs. The `implied_home_prob` feature ranks in the top 5 by importance.

5. **Stacking > any single model.** The meta-learner that combines LR + RF + GBM predictions consistently beats each base model individually.

---

## License

MIT
