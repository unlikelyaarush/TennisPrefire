"""
Match prediction CLI for TennisPrefire.

Loads the serialised feature engine and trained model — feature computation is
O(1) per match, no historical replay needed.

Usage:
    python predict.py                                          # interactive mode
    python predict.py --find-player "alcaraz"                 # look up a player ID
    python predict.py --p1-name "Carlos Alcaraz" --p1-id 207989 --p1-rank 2 \\
                      --p2-name "Novak Djokovic"  --p2-id 104925 --p2-rank 3 \\
                      --surface clay

Author: Aarush Channur
"""

import argparse
import os
import pickle
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

from config import Config
from data_transformation import (
    add_advanced_features,
    get_advanced_feature_columns,
    get_feature_columns,
    transform_for_prediction,
)
from feature_engineering import TennisFeatureEngine
from model import prepare_features


# ---------------------------------------------------------------------------
# Model / engine loader (cached after first call)
# ---------------------------------------------------------------------------

_cache = {}


def _load_bundle(cfg: Config):
    key = cfg.MODEL_PATH
    if key not in _cache:
        if not Path(cfg.MODEL_PATH).exists():
            raise FileNotFoundError(
                f"Model not found at '{cfg.MODEL_PATH}'. Run 'python train.py' first."
            )
        if not Path(cfg.ENGINE_PATH).exists():
            raise FileNotFoundError(
                f"Feature engine not found at '{cfg.ENGINE_PATH}'. Run 'python train.py' first."
            )
        with open(cfg.MODEL_PATH, 'rb') as f:
            bundle = pickle.load(f)
        model        = bundle['model']        if isinstance(bundle, dict) else bundle
        feature_cols = bundle['feature_cols'] if isinstance(bundle, dict) else (
            get_feature_columns() + get_advanced_feature_columns()
        )
        engine = TennisFeatureEngine.load(cfg.ENGINE_PATH)
        _cache[key] = (model, engine, feature_cols)
    return _cache[key]


# ---------------------------------------------------------------------------
# Core prediction
# ---------------------------------------------------------------------------

def predict_match(
    p1_id: int, p1_name: str, p1_rank: int,
    p2_id: int, p2_name: str, p2_rank: int,
    surface: str, date: str = None,
    p1_age: float = None, p2_age: float = None,
    cfg: Config = None,
) -> dict:
    """
    Predict the outcome of a single match.
    Returns a dict with predicted_winner, win_probability, confidence, and ELO info.
    """
    if cfg is None:
        cfg = Config()
    if date is None:
        date = datetime.today().strftime('%Y-%m-%d')

    model, engine, feature_cols = _load_bundle(cfg)

    match_df = pd.DataFrame([{
        'winner_id':   p1_id,   'loser_id':   p2_id,
        'winner_name': p1_name, 'loser_name': p2_name,
        'winner_rank': p1_rank, 'loser_rank': p2_rank,
        'surface':     surface, 'tourney_date': date,
    }])

    match_with_feats = engine.transform(match_df)

    if p1_age is not None:
        match_with_feats['winner_age'] = float(p1_age)
    if p2_age is not None:
        match_with_feats['loser_age'] = float(p2_age)

    transformed = transform_for_prediction(match_with_feats)
    enhanced    = add_advanced_features(transformed)

    for c in feature_cols:
        if c not in enhanced.columns:
            enhanced[c] = 0.0
    X = enhanced[feature_cols].fillna(0).values

    prob_p1 = float(model.predict_proba(X)[0][1])

    predicted_winner = p1_name if prob_p1 >= 0.5 else p2_name
    win_prob         = prob_p1 if prob_p1 >= 0.5 else 1.0 - prob_p1
    confidence       = abs(prob_p1 - 0.5) * 2.0

    p1_elo  = engine.get_player_elo(p1_id)
    p2_elo  = engine.get_player_elo(p2_id)
    p1_selo = engine.get_player_elo(p1_id, surface=surface)
    p2_selo = engine.get_player_elo(p2_id, surface=surface)

    default_elo = engine._elo.initial_elo
    warnings = []
    if p1_elo == default_elo:
        warnings.append(
            f"'{p1_name}' (ID {p1_id}) not found in training data. "
            f"Run: python predict.py --find-player \"{p1_name.split()[0]}\""
        )
    if p2_elo == default_elo:
        warnings.append(
            f"'{p2_name}' (ID {p2_id}) not found in training data. "
            f"Run: python predict.py --find-player \"{p2_name.split()[0]}\""
        )

    return {
        'player1': p1_name, 'player2': p2_name,
        'surface': surface, 'date': date,
        'predicted_winner':    predicted_winner,
        'p1_win_probability':  prob_p1,
        'win_probability':     win_prob,
        'confidence':          confidence,
        'player1_elo':         round(p1_elo,  1),
        'player2_elo':         round(p2_elo,  1),
        'elo_diff':            round(p1_elo - p2_elo, 1),
        'player1_surface_elo': round(p1_selo, 1),
        'player2_surface_elo': round(p2_selo, 1),
        'warnings':            warnings,
    }


def _print_result(r: dict):
    for w in r.get('warnings', []):
        print(f"\n  WARNING: {w}")

    print()
    print("=" * 60)
    print("  MATCH PREDICTION")
    print("=" * 60)
    print(f"  {r['player1']}  vs  {r['player2']}")
    print(f"  Surface : {r['surface'].title()}   |   Date: {r['date']}")
    print("-" * 60)
    print(f"  Predicted winner : {r['predicted_winner']}")
    print(f"  Win probability  : {r['win_probability']:.1%}")
    print(f"  Confidence       : {r['confidence']:.1%}")
    print("-" * 60)
    print(f"  ELO  (overall) :  {r['player1']} {r['player1_elo']:.0f}"
          f"  vs  {r['player2']} {r['player2_elo']:.0f}"
          f"  (diff {r['elo_diff']:+.0f})")
    print(f"  ELO  ({r['surface']:<6}) :  "
          f"{r['player1']} {r['player1_surface_elo']:.0f}"
          f"  vs  {r['player2']} {r['player2_surface_elo']:.0f}")
    print("=" * 60)
    print()


# ---------------------------------------------------------------------------
# Player ID search
# ---------------------------------------------------------------------------

def find_player_id(name_fragment: str, cfg: Config = None) -> pd.DataFrame:
    """Search training data for players whose name contains name_fragment."""
    if cfg is None:
        cfg = Config()

    for path in ("data/processed/atp_matches_with_features.csv",
                 "data/processed/cleaned_atp_matches.csv"):
        if Path(path).exists():
            break
    else:
        raise FileNotFoundError("No processed data found. Run 'python train.py' first.")

    df   = pd.read_csv(path, usecols=['winner_id', 'winner_name', 'loser_id', 'loser_name'])
    frag = name_fragment.lower()

    w = df[df['winner_name'].str.lower().str.contains(frag, na=False)][
        ['winner_id', 'winner_name']].rename(columns={'winner_id': 'player_id', 'winner_name': 'name'})
    l = df[df['loser_name'].str.lower().str.contains(frag, na=False)][
        ['loser_id', 'loser_name']].rename(columns={'loser_id': 'player_id', 'loser_name': 'name'})

    combined = pd.concat([w, l], ignore_index=True)
    return (combined.groupby(['player_id', 'name'])
                    .size()
                    .reset_index(name='matches')
                    .sort_values('matches', ascending=False)
                    .head(20))


# ---------------------------------------------------------------------------
# Interactive mode
# ---------------------------------------------------------------------------

_SURFACES = ['hard', 'clay', 'grass']


def _ask(prompt: str, default: str = None) -> str:
    suffix = f" [{default}]" if default else ""
    val = input(f"{prompt}{suffix}: ").strip()
    return val if val else (default or "")


def _ask_int(prompt: str, default: int = None) -> int:
    while True:
        try:
            return int(_ask(prompt, str(default) if default is not None else None))
        except ValueError:
            print("  Please enter a whole number.")


def _interactive(cfg: Config):
    print()
    print("=" * 60)
    print("  TENNISPREFIRE  —  Interactive Prediction")
    print("=" * 60)
    print("  Tip: run with --find-player <name> to look up a player ID.")
    print()

    p1_name = _ask("Player 1 name")
    p1_id   = _ask_int("Player 1 ID")
    p1_rank = _ask_int("Player 1 ATP rank", default=500)
    print()
    p2_name = _ask("Player 2 name")
    p2_id   = _ask_int("Player 2 ID")
    p2_rank = _ask_int("Player 2 ATP rank", default=500)
    print()
    surface = ""
    while surface.lower() not in _SURFACES:
        surface = _ask("Surface (hard/clay/grass)", default="hard")
    date = _ask("Match date (YYYY-MM-DD)", default=datetime.today().strftime('%Y-%m-%d'))

    _print_result(predict_match(
        p1_id, p1_name, p1_rank,
        p2_id, p2_name, p2_rank,
        surface, date, cfg=cfg,
    ))


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Predict the outcome of an ATP tennis match.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--p1-name",     type=str)
    parser.add_argument("--p1-id",       type=int)
    parser.add_argument("--p1-rank",     type=int,   default=500)
    parser.add_argument("--p1-age",      type=float, default=None)
    parser.add_argument("--p2-name",     type=str)
    parser.add_argument("--p2-id",       type=int)
    parser.add_argument("--p2-rank",     type=int,   default=500)
    parser.add_argument("--p2-age",      type=float, default=None)
    parser.add_argument("--surface",     type=str,   default="hard", choices=_SURFACES)
    parser.add_argument("--date",        type=str,   default=None)
    parser.add_argument("--find-player", type=str,   metavar="NAME")
    args = parser.parse_args()
    cfg  = Config()

    if args.find_player:
        results = find_player_id(args.find_player, cfg)
        print(f"\nPlayers matching '{args.find_player}':\n")
        print(results.to_string(index=False) if not results.empty
              else f"No players found matching '{args.find_player}'.")
        sys.exit(0)

    if all(v is not None for v in [args.p1_name, args.p1_id, args.p2_name, args.p2_id]):
        _print_result(predict_match(
            args.p1_id, args.p1_name, args.p1_rank,
            args.p2_id, args.p2_name, args.p2_rank,
            args.surface, args.date,
            p1_age=args.p1_age, p2_age=args.p2_age,
            cfg=cfg,
        ))
    else:
        _interactive(cfg)
