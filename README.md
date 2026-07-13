# TennisPrefire

**ATP tennis match outcome prediction using XGBoost and 44 years of historical data.**

Built by [Aarush Channur](https://github.com/unlikelyaarush)

---

## Results

| Confidence filter | Accuracy | Matches covered |
|---|---|---|
| All matches | **73.3%** | 100% (8,665) |
| \|ELO diff\| > 100 | **77.5%** | 46% |
| \|ELO diff\| > 150 | **80.6%** | 32% |
| \|ELO diff\| > 200 | **82.5%** | 21% |
| \|ELO diff\| > 250 | **85.8%** | 13% |

*Evaluated on 8,665 held-out matches from 2023–2025, never seen during training.*

---

## Tech Stack

`Python` · `XGBoost` · `scikit-learn` · `pandas` · `NumPy` · `matplotlib` · `seaborn`

---

## How It Works

### Pipeline

```
ATP CSVs (1981–2025)
      │
      ▼
 Data Cleaning        remove walkovers, validate scores, standardise surfaces
      │
      ▼
 Feature Engineering  single chronological pass — ELO, H2H, form, streaks, serve stats
      │
      ▼
 Classification       random P1/P2 assignment removes winner-position bias
 Transform
      │
      ▼
 XGBoost + HPO        RandomizedSearchCV → best params validated on 2022 hold-out
      │
      ▼
 Model + Engine       both serialised — predictions run in milliseconds
```

### Features (58 total)

| Category | Features |
|---|---|
| **ELO** | Overall, surface-specific, confidence-blended surface ELO, diff, ratio, momentum |
| **Form** | Exponentially-weighted win rate (last 50), win/loss streak |
| **Head-to-Head** | H2H wins, losses, net record |
| **Surface** | Surface win rate (last 20 matches), surface match count |
| **Physical** | Age diff, height diff |
| **Tournament** | Round, best-of-5 flag, Grand Slam / Masters / ATP500 / ATP250 flags |
| **Career** | Ace rate, double-fault rate, first-serve %, break-point save % |
| **Schedule** | Days since last match |

### Key Design Decisions

**Adaptive K-factor ELO** — New players (< 30 matches) receive K=40 so ratings converge quickly; veterans (≥ 100 matches) receive K=20 for stability. K interpolates linearly in between.

**Confidence-blended surface ELO** — A player with 3 Hard-court matches has an unreliable Hard ELO. The feature is blended with their overall ELO proportional to surface experience (capped at 30 matches for full weight).

**Exponentially weighted form** — A win from two years ago and a win from last week are not equal. Recent results carry more weight via exponential decay (α = 0.15).

**Serialisable feature engine** — `TennisFeatureEngine` processes the entire history in a single pass (vs. 8 separate passes previously) and serialises its state. New match predictions run in O(1) — no historical replay needed.

**Data leakage prevention** — ELO warmup (1981–1983) primes the rating system, but those matches are filtered out before any training or evaluation. All splits are strictly temporal.

---

## Quick Start

### Install

```bash
pip install -r requirements.txt
```

### Train

```bash
python train.py
```

Downloads ~45 CSV files, engineers features, tunes XGBoost (75 iterations × 3-fold CV), and saves the model. First run takes ~30–40 min; subsequent runs load the cached model in seconds.

```bash
python train.py --retune    # force new hyperparameter search
python train.py --retrain   # ignore cached model
python train.py --model rf  # use Random Forest instead
```

### Predict

```bash
# Find a player's ID
python predict.py --find-player "alcaraz"
python predict.py --find-player "djokovic"

# Predict a match
python predict.py \
  --p1-name "Carlos Alcaraz" --p1-id 207989 --p1-rank 2 \
  --p2-name "Novak Djokovic"  --p2-id 104925 --p2-rank 3 \
  --surface clay
```

**Output:**

```
============================================================
  MATCH PREDICTION
============================================================
  Carlos Alcaraz  vs  Novak Djokovic
  Surface : Clay   |   Date: 2026-06-16
------------------------------------------------------------
  Predicted winner : Carlos Alcaraz
  Win probability  : 57.3%
  Confidence       : 14.5%
------------------------------------------------------------
  ELO  (overall) :  Carlos Alcaraz 2085  vs  Novak Djokovic 2150  (diff -64)
  ELO  (clay   ) :  Carlos Alcaraz 1948  vs  Novak Djokovic 2022
============================================================
```

**Interactive mode:**

```bash
python predict.py
```

---

## Project Structure

```
TennisPrefire/
├── train.py          # Full training pipeline
├── predict.py        # Prediction CLI
├── config.py         # All configuration
│
├── src/
│   ├── feature_engineering.py   # TennisFeatureEngine (single-pass, serialisable)
│   ├── data_transformation.py   # Classification transform + advanced features
│   ├── model.py                 # Temporal split, training helpers, evaluation
│   ├── data_loader.py           # Download ATP CSVs
│   ├── data_cleaning.py         # Validation and normalisation
│   ├── evaluate.py              # Feature importance and confusion matrix plots
│   ├── diagnostics.py           # Feature quality analysis
│   └── __init__.py
│
├── data/                        # Downloaded and processed data (git-ignored)
├── models/                      # Saved model + engine state (git-ignored)
└── requirements.txt
```

---

## Configuration

All settings are in `config.py`:

```python
@dataclass
class Config:
    START_YEAR      = 1981
    END_YEAR        = 2025
    SPLIT_DATE      = '2023-01-01'   # train / test boundary
    VAL_SPLIT_DATE  = '2022-01-01'   # train / validation boundary
    FORM_WINDOW     = 50             # recent form rolling window
    SURFACE_WINDOW  = 20             # surface win-rate rolling window
    WARMUP_YEARS    = 2              # ELO warm-up period (not used for training)
    TUNING_N_ITER   = 75             # hyperparameter search iterations
    MODEL_PATH      = 'models/tennis_model.pkl'
    ENGINE_PATH     = 'models/feature_engine.pkl'
```

---

## Data Source

ATP match data is sourced from [TML-Database](https://github.com/Tennismylife/TML-Database) (1968–2025), with [Jeff Sackmann's tennis_atp](https://github.com/JeffSackmann/tennis_atp) as fallback. Both are downloaded automatically on first run.

---

## Author

**Aarush Channur** · [github.com/unlikelyaarush](https://github.com/unlikelyaarush)
