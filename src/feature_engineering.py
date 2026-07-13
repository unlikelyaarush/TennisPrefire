"""
Stateful feature engineering for ATP tennis match prediction.

The core class is TennisFeatureEngine, which processes an entire historical
dataset in a single chronological pass and serialises its state so that new
match features can be computed in O(1) time — no historical replay needed.

Author: Aarush Channur
"""

import pickle
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Picklable factory functions
# lambda closures cannot be pickled, so we use module-level callables instead
# ---------------------------------------------------------------------------

def _new_h2h():
    return {'wins': 0, 'losses': 0}


def _new_career_stats():
    return {
        'aces': 0.0, 'double_faults': 0.0, 'serve_points': 0.0,
        'first_serve_in': 0.0, 'first_serve_won': 0.0, 'second_serve_won': 0.0,
        'service_games': 0.0, 'bp_saved': 0.0, 'bp_faced': 0.0,
        'matches_with_stats': 0,
    }


class _DequeFactory:
    """Picklable callable that returns a bounded deque — safe as defaultdict factory."""
    def __init__(self, maxlen: int):
        self.maxlen = maxlen

    def __call__(self):
        return deque(maxlen=self.maxlen)


# ---------------------------------------------------------------------------
# ELO rating system
# ---------------------------------------------------------------------------

class EloRatingSystem:
    """
    Adaptive-K ELO system for ATP players.

    New players (<30 matches) receive K=40 so ratings converge quickly.
    Veterans (≥100 matches) receive K=20 for stability.
    K is linearly interpolated in between.
    """

    K_HIGH = 40
    K_LOW  = 20
    K_RAMP_START = 30
    K_RAMP_END   = 100

    def __init__(self, initial_elo: int = 1500):
        self.initial_elo = initial_elo
        self.player_elos:         Dict = {}
        self.player_surface_elos: Dict = {}
        self.player_match_counts: Dict = {}

    def _k(self, player_id) -> float:
        n = self.player_match_counts.get(player_id, 0)
        if n < self.K_RAMP_START:
            return self.K_HIGH
        if n >= self.K_RAMP_END:
            return self.K_LOW
        t = (n - self.K_RAMP_START) / (self.K_RAMP_END - self.K_RAMP_START)
        return self.K_HIGH + t * (self.K_LOW - self.K_HIGH)

    def expected_score(self, a: float, b: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((b - a) / 400.0))

    def get_elo(self, player_id) -> float:
        return self.player_elos.get(player_id, self.initial_elo)

    def get_surface_elo(self, player_id, surface: str) -> float:
        return self.player_surface_elos.get(player_id, {}).get(surface, self.initial_elo)

    def get_surface_match_count(self, player_id, surface: str) -> int:
        return self.player_match_counts.get((player_id, surface), 0)

    def process_match(self, winner_id, loser_id, surface: Optional[str] = None):
        k_w, k_l   = self._k(winner_id), self._k(loser_id)
        w_elo, l_elo = self.get_elo(winner_id), self.get_elo(loser_id)
        exp = self.expected_score(w_elo, l_elo)

        self.player_elos[winner_id] = w_elo + k_w * (1.0 - exp)
        self.player_elos[loser_id]  = l_elo + k_l * (0.0 - (1.0 - exp))
        self.player_match_counts[winner_id] = self.player_match_counts.get(winner_id, 0) + 1
        self.player_match_counts[loser_id]  = self.player_match_counts.get(loser_id,  0) + 1

        if surface in ('Hard', 'Clay', 'Grass'):
            sw, sl = self.get_surface_elo(winner_id, surface), self.get_surface_elo(loser_id, surface)
            s_exp  = self.expected_score(sw, sl)
            self.player_surface_elos.setdefault(winner_id, {})[surface] = sw + k_w * (1.0 - s_exp)
            self.player_surface_elos.setdefault(loser_id,  {})[surface] = sl + k_l * (0.0 - (1.0 - s_exp))
            self.player_match_counts[(winner_id, surface)] = self.player_match_counts.get((winner_id, surface), 0) + 1
            self.player_match_counts[(loser_id,  surface)] = self.player_match_counts.get((loser_id,  surface), 0) + 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_surface(surface) -> Optional[str]:
    """Map surface string to 'Hard', 'Clay', or 'Grass'. Returns None if unrecognised."""
    if surface is None:
        return None
    try:
        if pd.isna(surface):
            return None
    except (TypeError, ValueError):
        pass
    s = str(surface).strip().upper()
    if s in ('HARD', 'HARD COURT', 'CARPET'):
        return 'Hard'
    if s == 'CLAY':
        return 'Clay'
    if s in ('GRASS', 'GRASS COURT'):
        return 'Grass'
    return None


def _safe_stat(val) -> float:
    """Return 0 for NaN/None, otherwise the numeric value."""
    if val is None:
        return 0
    try:
        if pd.isna(val):
            return 0
    except (TypeError, ValueError):
        pass
    return val


def _ewm_form(history, alpha: float = 0.15) -> float:
    """
    Exponentially weighted win rate from a result history deque.
    Recent results are weighted more heavily than older ones.
    Returns 0.5 (neutral) when no history is available.
    """
    if not history:
        return 0.5
    weight, total = 0.0, 0.0
    decay = 1.0
    for result in reversed(history):
        total  += decay * result
        weight += decay
        decay  *= (1.0 - alpha)
    return total / weight


# ---------------------------------------------------------------------------
# TennisFeatureEngine
# ---------------------------------------------------------------------------

class TennisFeatureEngine:
    """
    Stateful, single-pass feature engine for tennis match prediction.

    fit_transform() processes the full historical dataset in one chronological
    pass, building all features simultaneously and storing the resulting state.
    transform() uses that saved state to compute features for new matches in O(1).
    """

    def __init__(self, form_window: int = 50, surface_window: int = 20):
        self.form_window    = form_window
        self.surface_window = surface_window

        self._elo            = EloRatingSystem()
        self._h2h            = defaultdict(_new_h2h)
        self._recent_form    = defaultdict(_DequeFactory(form_window))
        self._total_matches  = defaultdict(int)
        self._win_streaks    = defaultdict(int)
        self._loss_streaks   = defaultdict(int)
        self._surface_form   = defaultdict(_DequeFactory(surface_window))
        self._last_match:    Dict = {}
        self._career_stats   = defaultdict(_new_career_stats)
        self._birth_year:    Dict = {}

    # ------------------------------------------------------------------
    # Internal: feature extraction and state update
    # ------------------------------------------------------------------

    def _get_features(self, winner_id, loser_id, surface, match_date=None) -> dict:
        """Return pre-match features for a winner/loser pair without updating state."""
        surf = normalize_surface(surface)

        w_elo, l_elo = self._elo.get_elo(winner_id), self._elo.get_elo(loser_id)
        w_se  = self._elo.get_surface_elo(winner_id, surf) if surf in ('Hard', 'Clay', 'Grass') else w_elo
        l_se  = self._elo.get_surface_elo(loser_id,  surf) if surf in ('Hard', 'Clay', 'Grass') else l_elo

        # Blend surface ELO with overall ELO weighted by sample size
        _SURF_CONF_CAP = 30
        w_sc = min(self._elo.get_surface_match_count(winner_id, surf), _SURF_CONF_CAP) / _SURF_CONF_CAP if surf else 0
        l_sc = min(self._elo.get_surface_match_count(loser_id,  surf), _SURF_CONF_CAP) / _SURF_CONF_CAP if surf else 0
        w_bse = w_sc * w_se + (1 - w_sc) * w_elo
        l_bse = l_sc * l_se + (1 - l_sc) * l_elo

        pw, pl = (winner_id, loser_id), (loser_id, winner_id)

        w_form = _ewm_form(self._recent_form[winner_id])
        l_form = _ewm_form(self._recent_form[loser_id])

        w_sf = self._surface_form[(winner_id, surf)]
        l_sf = self._surface_form[(loser_id,  surf)]
        w_sfr = float(np.mean(w_sf)) if w_sf else 0.5
        l_sfr = float(np.mean(l_sf)) if l_sf else 0.5

        w_last = self._last_match.get(winner_id)
        l_last = self._last_match.get(loser_id)
        w_days = (match_date - w_last).days if match_date and w_last else 30
        l_days = (match_date - l_last).days if match_date and l_last else 30

        def _career(stats):
            sp, fs, bp = stats['serve_points'], stats['first_serve_in'], stats['bp_faced']
            m = stats['matches_with_stats']
            return (
                stats['aces'] / sp if sp > 0 and m > 0 else 0.0,
                stats['double_faults'] / sp if sp > 0 and m > 0 else 0.0,
                stats['first_serve_in'] / sp if sp > 0 else 0.6,
                stats['first_serve_won'] / fs if fs > 0 else 0.7,
                stats['bp_saved'] / bp if bp > 0 else 0.6,
            )

        w_ace, w_df, w_fsp, w_fsw, w_bpc = _career(self._career_stats[winner_id])
        l_ace, l_df, l_fsp, l_fsw, l_bpc = _career(self._career_stats[loser_id])

        return {
            'winner_elo': w_elo,            'loser_elo': l_elo,
            'winner_surface_elo': w_se,     'loser_surface_elo': l_se,
            'winner_blended_surface_elo': w_bse, 'loser_blended_surface_elo': l_bse,
            'winner_surface_matches': self._elo.get_surface_match_count(winner_id, surf) if surf else 0,
            'loser_surface_matches':  self._elo.get_surface_match_count(loser_id,  surf) if surf else 0,
            'winner_h2h_wins':   self._h2h[pw]['wins'],
            'winner_h2h_losses': self._h2h[pw]['losses'],
            'loser_h2h_wins':    self._h2h[pl]['wins'],
            'loser_h2h_losses':  self._h2h[pl]['losses'],
            'winner_recent_form': w_form,   'loser_recent_form': l_form,
            'winner_total_matches': self._total_matches[winner_id],
            'loser_total_matches':  self._total_matches[loser_id],
            'winner_win_streak':  self._win_streaks[winner_id],
            'winner_loss_streak': self._loss_streaks[winner_id],
            'loser_win_streak':   self._win_streaks[loser_id],
            'loser_loss_streak':  self._loss_streaks[loser_id],
            'winner_surface_win_rate': w_sfr, 'loser_surface_win_rate': l_sfr,
            'winner_days_since_last_match': w_days, 'loser_days_since_last_match': l_days,
            'winner_ace_rate': w_ace,       'loser_ace_rate': l_ace,
            'winner_df_rate': w_df,         'loser_df_rate': l_df,
            'winner_first_serve_pct': w_fsp, 'loser_first_serve_pct': l_fsp,
            'winner_first_serve_won_pct': w_fsw, 'loser_first_serve_won_pct': l_fsw,
            'winner_bp_conversion_pct': w_bpc, 'loser_bp_conversion_pct': l_bpc,
        }

    def _update_state(self, winner_id, loser_id, surface, match_date=None, row=None):
        """Update all state dicts after a match result is known."""
        surf = normalize_surface(surface)
        self._elo.process_match(winner_id, loser_id, surf)

        pw, pl = (winner_id, loser_id), (loser_id, winner_id)
        self._h2h[pw]['wins']   += 1
        self._h2h[pl]['losses'] += 1

        self._recent_form[winner_id].append(1)
        self._recent_form[loser_id].append(0)

        self._total_matches[winner_id] += 1
        self._total_matches[loser_id]  += 1

        self._win_streaks[winner_id]  += 1
        self._loss_streaks[winner_id]  = 0
        self._loss_streaks[loser_id]  += 1
        self._win_streaks[loser_id]    = 0

        self._surface_form[(winner_id, surf)].append(1)
        self._surface_form[(loser_id,  surf)].append(0)

        if match_date is not None:
            self._last_match[winner_id] = match_date
            self._last_match[loser_id]  = match_date

        # Estimate birth year from age at match time
        if row is not None and match_date is not None:
            match_year = match_date.year + match_date.timetuple().tm_yday / 365.25
            for pid, age_attr in ((winner_id, 'winner_age'), (loser_id, 'loser_age')):
                age = getattr(row, age_attr, None)
                if age is not None and pd.notna(age):
                    self._birth_year[pid] = match_year - float(age)

        # Career serve statistics
        if row is not None:
            for pid, prefix in ((winner_id, 'w'), (loser_id, 'l')):
                ace  = getattr(row, f'{prefix}_ace',  None)
                svpt = getattr(row, f'{prefix}_svpt', None)
                if ace is not None and pd.notna(ace) and svpt is not None and pd.notna(svpt):
                    cs = self._career_stats[pid]
                    cs['aces']             += _safe_stat(ace)
                    cs['double_faults']    += _safe_stat(getattr(row, f'{prefix}_df',      None))
                    cs['serve_points']     += _safe_stat(svpt)
                    cs['first_serve_in']   += _safe_stat(getattr(row, f'{prefix}_1stIn',   None))
                    cs['first_serve_won']  += _safe_stat(getattr(row, f'{prefix}_1stWon',  None))
                    cs['second_serve_won'] += _safe_stat(getattr(row, f'{prefix}_2ndWon',  None))
                    cs['service_games']    += _safe_stat(getattr(row, f'{prefix}_SvGms',   None))
                    cs['bp_saved']         += _safe_stat(getattr(row, f'{prefix}_bpSaved', None))
                    cs['bp_faced']         += _safe_stat(getattr(row, f'{prefix}_bpFaced', None))
                    cs['matches_with_stats'] += 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame,
                      filter_early_matches: bool = True,
                      warmup_years: int = 2) -> pd.DataFrame:
        """
        Process the full historical dataset in a single chronological pass.

        Builds all features simultaneously and updates internal state after each match.
        Warmup matches are filtered out after feature computation so the ELO system
        is properly primed without leaking future data into training.
        """
        print("\n" + "="*50)
        print("FEATURE ENGINEERING  (single pass)")
        print("="*50 + "\n")

        df = df.copy()
        df['tourney_date'] = pd.to_datetime(df['tourney_date'])
        df = df.sort_values('tourney_date').reset_index(drop=True)
        print(f"Processing {len(df):,} matches …\n")

        feature_rows = []
        for row in df.itertuples(index=False):
            feature_rows.append(
                self._get_features(row.winner_id, row.loser_id, row.surface, row.tourney_date)
            )
            self._update_state(row.winner_id, row.loser_id, row.surface, row.tourney_date, row)

        feat_df = pd.DataFrame(feature_rows, index=df.index)
        df = pd.concat([df, feat_df], axis=1)

        if filter_early_matches:
            df['_year'] = df['tourney_date'].dt.year
            min_yr, cutoff = int(df['_year'].min()), int(df['_year'].min()) + warmup_years
            before = len(df)
            df = df[df['_year'] > cutoff].copy().drop('_year', axis=1)
            print(f"Filtered {before - len(df):,} warmup rows (≤{cutoff}); "
                  f"{len(df):,} matches remain from {cutoff + 1}")

        print("\n" + "="*50)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*50 + "\n")
        return df.reset_index(drop=True)

    def transform(self, match_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features for new upcoming matches using the saved historical state.
        Runs in O(1) per match — no historical replay required.
        """
        match_df = match_df.copy()
        match_df['tourney_date'] = pd.to_datetime(match_df['tourney_date'])

        feature_rows = [
            self._get_features(row.winner_id, row.loser_id, row.surface, row.tourney_date)
            for row in match_df.itertuples(index=False)
        ]
        result = pd.concat([match_df, pd.DataFrame(feature_rows, index=match_df.index)], axis=1)

        birth_years = getattr(self, '_birth_year', {})
        if birth_years:
            if 'winner_age' not in result.columns:
                result['winner_age'] = pd.array(
                    [self.get_player_age(row.winner_id, as_of_date=row.tourney_date)
                     for row in result.itertuples(index=False)],
                    dtype='Float64',
                )
            if 'loser_age' not in result.columns:
                result['loser_age'] = pd.array(
                    [self.get_player_age(row.loser_id, as_of_date=row.tourney_date)
                     for row in result.itertuples(index=False)],
                    dtype='Float64',
                )
        return result

    def get_player_elo(self, player_id, surface: Optional[str] = None) -> float:
        """Return current overall or surface-specific ELO for a player."""
        if surface:
            surf = normalize_surface(surface)
            if surf in ('Hard', 'Clay', 'Grass'):
                return self._elo.get_surface_elo(player_id, surf)
        return self._elo.get_elo(player_id)

    def get_player_age(self, player_id, as_of_date=None) -> Optional[float]:
        """Return estimated current age derived from training data, or None if unknown."""
        birth_year = getattr(self, '_birth_year', {}).get(player_id)
        if birth_year is None:
            return None
        if as_of_date is None:
            from datetime import date as _date
            as_of_date = _date.today()
        d = pd.Timestamp(as_of_date)
        current_year = d.year + d.timetuple().tm_yday / 365.25
        return current_year - birth_year

    def save(self, path: str):
        """Serialise engine state to disk."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Feature engine saved → {path}")

    @classmethod
    def load(cls, path: str) -> 'TennisFeatureEngine':
        """Load a previously serialised engine state."""
        with open(path, 'rb') as f:
            return pickle.load(f)


# ---------------------------------------------------------------------------
# Convenience alias
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame,
                      filter_early_matches: bool = True,
                      warmup_years: int = 2) -> pd.DataFrame:
    """Build all features for a historical dataset using a fresh engine."""
    return TennisFeatureEngine().fit_transform(
        df, filter_early_matches=filter_early_matches, warmup_years=warmup_years
    )
