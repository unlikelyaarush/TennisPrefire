# TennisPrefire

**ATP tennis match prediction using XGBoost, adaptive ELO ratings, and 44 years of historical data.**

> 73% overall accuracy · 80%+ on high-confidence matches · 131,896 training matches (1984–2022)

---

## Results

| Confidence filter | Accuracy | Coverage |
|---|---|---|
| All matches | **73.3%** | 100% |
| ELO diff > 100 | **77.5%** | 46% |
| ELO diff > 150 | **80.6%** | 32% |
| ELO diff > 200 | **82.5%** | 21% |
| ELO diff > 250 | **85.8%** | 13% |

*Evaluated on 8,665 held-out matches from 2023–2025 (never seen during training).*

---

## How It Works

### Pipeline

```
Raw ATP CSVs (1981–2025)
        │
        ▼
  Data Cleaning          ← remove walkovers, validate scores, standardise surfaces
        │
        ▼
 Feature Engineering     ← single-pass stateful engine (8× faster than multi-pass)
        │
        ▼
  Classification          ← random P1/P2 assignment removes winner-position bias
  Transform
        │
        ▼
 XGBoost + Hyperparameter ← RandomizedSearchCV, validated on 2022 hold-out
 Tuning
        │
        ▼
  Evaluation + Save       ← model.pkl + feature_engine.pkl
```

### Features (58 total)

| Category | Features |
|---|---|
| **ELO** | Overall ELO, surface-specific ELO, blended ELO (confidence-weighted), ELO diff, ratio, momentum |
| **Form** | Exponentially-weighted win rate (last 50 matches), win/loss streak |
| **Head-to-Head** | H2H wins, losses, net diff |
| **Surface** | Surface win rate (last 20 matches), surface ELO, surface match count |
| **Physical** | Age, height, age diff, height diff |
| **Tournament** | Round, best-of, Grand Slam / Masters / ATP500 / ATP250 flags |
| **Career** | Total matches, ace rate, double fault rate, first serve %, break point save % |
| **Schedule** | Days since last match |

### ELO System Highlights

- **Adaptive K-factor** — new players (< 30 matches): K=40; veterans (≥ 100 matches): K=20. Ratings converge faster and stabilise correctly.
- **Surface-specific ELO** — separate ratings for Hard, Clay, and Grass
- **Confidence-blended surface ELO** — a player with 3 Hard matches is weighted toward their overall ELO; only players with 30+ surface matches get full surface ELO weight
- **State serialisation** — the entire ELO/form state is saved after training, so predictions are instantaneous (no replaying 44 years of data)

---

## Quick Start

### 1. Install

```bash
pip install -r requirements.txt
```

### 2. Train

```bash
python train.py
```

First run downloads ~45 CSV files, engineers features, tunes XGBoost (75 iterations × 3-fold CV), and saves the model. Takes ~30–40 min on first run; subsequent runs load the cached model in seconds.

```bash
python train.py --retune    # force new hyperparameter search
python train.py --retrain   # force retrain even if cached model exists
python train.py --model rf  # use Random Forest instead of XGBoost
```

### 3. Predict

**Find a player's ID:**
```bash
python predict.py --find-player "alcaraz"
python predict.py --find-player "djokovic"
```

**Predict a match:**
```bash
python predict.py --p1-name "Novak Djokovic" --p1-id 104925 --p1-rank 3 --p2-name "Carlos Alcaraz" --p2-id 207989 --p2-rank 2 --surface clay
```

**Output:**
```
============================================================
  MATCH PREDICTION
============================================================
  Novak Djokovic  vs  Carlos Alcaraz
  Surface : Clay   |   Date: 2026-06-16
------------------------------------------------------------
  Predicted winner : Carlos Alcaraz
  Win probability  : 57.3%
  Confidence       : 14.5%
------------------------------------------------------------
  ELO  (overall) :  Novak Djokovic 2150  vs  Carlos Alcaraz 2085  (diff +64)
  ELO  (clay   ) :  Novak Djokovic 2022  vs  Carlos Alcaraz 1948
============================================================
```

**Interactive mode** (prompts for everything):
```bash
python predict.py
```

---

## Project Structure

```
TennisPrefire/
├── train.py                  # Full training pipeline (XGBoost or RF)
├── predict.py                # Fast prediction CLI
├── config.py                 # All configuration in one place
│
├── src/
│   ├── feature_engineering.py   # TennisFeatureEngine — single-pass stateful engine
│   ├── data_transformation.py   # P1/P2 classification transform + advanced features
│   ├── model.py                 # Temporal split, training, evaluation
│   ├── data_loader.py           # Download ATP CSVs from Jeff Sackmann
│   ├── data_cleaning.py         # Validation, deduplication, normalisation
│   ├── evaluate.py              # Plots: feature importance, confusion matrix
│   ├── diagnostics.py           # Feature quality analysis
│   └── __init__.py
│
├── data/
│   ├── raw/                  # Downloaded ATP CSVs (git-ignored)
│   └── processed/            # Cleaned + feature-engineered data (git-ignored)
│
├── models/                   # Saved model + engine state (git-ignored)
├── plots/                    # Generated charts (git-ignored)
└── requirements.txt
```

---

## Configuration

All settings live in `config.py` — edit once, applies everywhere:

```python
@dataclass
class Config:
    START_YEAR      = 1981      # first year of training data
    END_YEAR        = 2025      # last year of training data
    SPLIT_DATE      = '2023-01-01'   # train/test boundary
    FORM_WINDOW     = 50        # rolling window for recent form
    SURFACE_WINDOW  = 20        # rolling window for surface win rate
    WARMUP_YEARS    = 2         # years used purely for ELO warm-up
    TUNING_N_ITER   = 75        # hyperparameter search iterations
    MODEL_PATH      = 'models/tennis_model.pkl'
    ENGINE_PATH     = 'models/feature_engine.pkl'
```

---

## Technical Notes

### Why `TennisFeatureEngine`?

The original implementation made **8 separate passes** through 130k rows of data — one per feature group (ELO, H2H, form, streaks, etc.). The `TennisFeatureEngine` class does it in a **single chronological pass**, which is ~8× faster and, more importantly, makes the state serialisable. After training, the engine's internal dicts (ELO ratings, H2H records, form deques, birth years) are pickled. A prediction for any new match then runs in milliseconds — no historical replay.

### Data Leakage Prevention

All features are computed **strictly from past matches only**. The ELO warmup period (1981–1983) is used to prime the rating system but those matches are **filtered out before any model training or evaluation**. The train/val/test split is purely temporal.

### Confidence Filtering

Rather than predicting every match, the system is most useful when filtering to matches where the model has strong signal (large ELO gap). At `|elo_diff| > 250`, accuracy reaches **85.8%** — the model is essentially only wrong on genuine upsets.

---

## Data Source

All match data is sourced from [Jeff Sackmann's tennis_atp](https://github.com/JeffSackmann/tennis_atp) — the most comprehensive public ATP dataset, covering 1968–present. The data loader downloads it automatically on first run.

---

## Requirements

```
Python 3.9+
xgboost
scikit-learn
pandas
numpy
matplotlib
seaborn
requests
beautifulsoup4
lxml
```

Install everything with: `pip install -r requirements.txt`

---

## License

MIT
