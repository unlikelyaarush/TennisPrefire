"""
Feature engineering module for tennis match prediction.

Provides two interfaces:
  1. TennisFeatureEngine (recommended) — a stateful class that processes the entire
     dataset in a SINGLE PASS (vs. 8 separate passes previously).  Its state is
     picklable, so predictions can reuse the trained state without replaying history.

  2. Legacy free-functions (calculate_elo_features, engineer_features, …) — kept for
     backward compatibility; they delegate to TennisFeatureEngine internally.
"""

import pickle
from collections import defaultdict, deque
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


# ---------------------------------------------------------------------------
# Picklable factory functions (lambdas cannot be pickled — use named functions)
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
# ELO system
# ---------------------------------------------------------------------------

class EloRatingSystem:
    """
    ELO rating system with adaptive K-factor.

    New players (< 30 matches) get K=40 so their rating moves quickly to their
    true level.  Established players (≥ 100 matches) get K=20 so ratings are
    more stable.  In between, K is linearly interpolated.

    This is a well-established improvement over fixed-K ELO and directly
    improves the quality of the most predictive feature in the model.
    """

    K_HIGH  = 40   # K for new players  (< 30 matches)
    K_LOW   = 20   # K for veterans     (≥ 100 matches)
    K_RAMP_START = 30
    K_RAMP_END   = 100

    def __init__(self, initial_elo: int = 1500):
        self.initial_elo = initial_elo
        # Plain dicts — no lambda closures so the object is always picklable
        self.player_elos:         Dict = {}
        self.player_surface_elos: Dict = {}
        self.player_match_counts: Dict = {}   # total matches per player

    def _k(self, player_id) -> float:
        """Adaptive K-factor based on career match count."""
        n = self.player_match_counts.get(player_id, 0)
        if n < self.K_RAMP_START:
            return self.K_HIGH
        if n >= self.K_RAMP_END:
            return self.K_LOW
        t = (n - self.K_RAMP_START) / (self.K_RAMP_END - self.K_RAMP_START)
        return self.K_HIGH + t * (self.K_LOW - self.K_HIGH)

    def expected_score(self, player_elo: float, opponent_elo: float) -> float:
        return 1.0 / (1.0 + 10.0 ** ((opponent_elo - player_elo) / 400.0))

    def get_elo(self, player_id) -> float:
        return self.player_elos.get(player_id, self.initial_elo)

    def get_surface_elo(self, player_id, surface: str) -> float:
        return self.player_surface_elos.get(player_id, {}).get(surface, self.initial_elo)

    def get_surface_match_count(self, player_id, surface: str) -> int:
        """How many matches on this surface this player has played."""
        return self.player_match_counts.get((player_id, surface), 0)

    def process_match(self, winner_id, loser_id, surface: Optional[str] = None):
        k_w = self._k(winner_id)
        k_l = self._k(loser_id)

        w_elo = self.get_elo(winner_id)
        l_elo = self.get_elo(loser_id)
        exp   = self.expected_score(w_elo, l_elo)

        self.player_elos[winner_id] = w_elo + k_w * (1.0 - exp)
        self.player_elos[loser_id]  = l_elo + k_l * (0.0 - (1.0 - exp))

        self.player_match_counts[winner_id] = self.player_match_counts.get(winner_id, 0) + 1
        self.player_match_counts[loser_id]  = self.player_match_counts.get(loser_id,  0) + 1

        if surface in ('Hard', 'Clay', 'Grass'):
            sw_elo = self.get_surface_elo(winner_id, surface)
            sl_elo = self.get_surface_elo(loser_id,  surface)
            s_exp  = self.expected_score(sw_elo, sl_elo)
            # Use the same adaptive K for surface ELO too
            self.player_surface_elos.setdefault(winner_id, {})[surface] = sw_elo + k_w * (1.0 - s_exp)
            self.player_surface_elos.setdefault(loser_id,  {})[surface] = sl_elo + k_l * (0.0 - (1.0 - s_exp))
            # Track surface-specific match counts for confidence scoring
            self.player_match_counts[(winner_id, surface)] = self.player_match_counts.get((winner_id, surface), 0) + 1
            self.player_match_counts[(loser_id,  surface)] = self.player_match_counts.get((loser_id,  surface), 0) + 1


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def normalize_surface(surface) -> Optional[str]:
    """
    Map surface value to 'Hard', 'Clay', or 'Grass'.
    Returns None for unknown/missing surfaces so callers fall back to overall ELO.
    """
    if surface is None:
        return None
    try:
        if pd.isna(surface):
            return None
    except (TypeError, ValueError):
        pass
    s = str(surface).strip().upper()
    if s in ('HARD', 'HARD COURT'):
        return 'Hard'
    if s == 'CLAY':
        return 'Clay'
    if s in ('GRASS', 'GRASS COURT'):
        return 'Grass'
    if s == 'CARPET':
        return 'Hard'
    return None


def _ewm_form(history, alpha: float = 0.15) -> float:
    """
    Exponentially weighted win rate from a deque of 1s (wins) and 0s (losses).
    alpha=0.15 means the most recent match has roughly 3x the weight of a match
    10 games ago, giving a meaningful recency bias without ignoring history.
    Returns 0.5 (neutral) when no history is available.
    """
    if not history:
        return 0.5
    weight, total = 0.0, 0.0
    decay = 1.0
    for result in reversed(history):   # most recent first
        total  += decay * result
        weight += decay
        decay  *= (1.0 - alpha)
    return total / weight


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


# ---------------------------------------------------------------------------
# TennisFeatureEngine — single-pass, stateful, serializable
# ---------------------------------------------------------------------------

class TennisFeatureEngine:
    """
    Stateful feature engine that computes all features in a SINGLE PASS.

    Key advantages over the old 8-function approach:
      - 8× faster  (one pass through ~100 k rows, not eight)
      - State is pickled after fit_transform(), so predict() is instantaneous —
        no need to replay 44 years of history for each new match.
    """

    def __init__(self, form_window: int = 50, surface_window: int = 20):
        self.form_window = form_window
        self.surface_window = surface_window

        self._elo = EloRatingSystem()
        # Use module-level named callables — lambdas cannot be pickled
        self._h2h: Dict          = defaultdict(_new_h2h)
        self._recent_form: Dict  = defaultdict(_DequeFactory(form_window))
        self._total_matches: Dict = defaultdict(int)   # int is a builtin — picklable
        self._win_streaks: Dict  = defaultdict(int)
        self._loss_streaks: Dict = defaultdict(int)
        self._surface_form: Dict = defaultdict(_DequeFactory(surface_window))
        self._last_match: Dict   = {}
        self._career_stats: Dict = defaultdict(_new_career_stats)
        # Birth year estimated from (match_date.year - player_age) — used to
        # compute current age at prediction time without needing user input
        self._birth_year: Dict   = {}   # player_id -> float (fractional year)

    # ------------------------------------------------------------------
    # Core feature / state methods
    # ------------------------------------------------------------------

    def _get_features(self, winner_id, loser_id, surface, match_date=None) -> dict:
        """Return pre-match features for a winner/loser pair (state NOT updated here)."""
        surf = normalize_surface(surface)

        w_elo = self._elo.get_elo(winner_id)
        l_elo = self._elo.get_elo(loser_id)
        if surf in ('Hard', 'Clay', 'Grass'):
            w_se = self._elo.get_surface_elo(winner_id, surf)
            l_se = self._elo.get_surface_elo(loser_id, surf)
        else:
            w_se, l_se = w_elo, l_elo

        pw, pl = (winner_id, loser_id), (loser_id, winner_id)

        w_hist = self._recent_form[winner_id]
        l_hist = self._recent_form[loser_id]
        # Exponentially weighted form: recent matches count more than older ones
        w_form = _ewm_form(w_hist)
        l_form = _ewm_form(l_hist)

        w_sf = self._surface_form[(winner_id, surf)]
        l_sf = self._surface_form[(loser_id, surf)]
        w_sfr = float(np.mean(w_sf)) if w_sf else 0.5
        l_sfr = float(np.mean(l_sf)) if l_sf else 0.5

        # Surface ELO confidence: discount if player has few surface matches
        w_surf_count = self._elo.get_surface_match_count(winner_id, surf) if surf else 0
        l_surf_count = self._elo.get_surface_match_count(loser_id,  surf) if surf else 0

        w_last = self._last_match.get(winner_id)
        l_last = self._last_match.get(loser_id)
        if match_date is not None:
            w_days = (match_date - w_last).days if w_last is not None else 30
            l_days = (match_date - l_last).days if l_last is not None else 30
        else:
            w_days = l_days = 30

        def _career(stats):
            sp = stats['serve_points']
            fs = stats['first_serve_in']
            bp = stats['bp_faced']
            ace_r  = stats['aces'] / sp if sp > 0 and stats['matches_with_stats'] > 0 else 0.0
            df_r   = stats['double_faults'] / sp if sp > 0 and stats['matches_with_stats'] > 0 else 0.0
            fs_pct = stats['first_serve_in'] / sp if sp > 0 else 0.6
            fsw    = stats['first_serve_won'] / fs if fs > 0 else 0.7
            bp_c   = stats['bp_saved'] / bp if bp > 0 else 0.6
            return ace_r, df_r, fs_pct, fsw, bp_c

        w_ace, w_df, w_fsp, w_fsw, w_bpc = _career(self._career_stats[winner_id])
        l_ace, l_df, l_fsp, l_fsw, l_bpc = _career(self._career_stats[loser_id])

        # Surface ELO blended with overall ELO, weighted by confidence (sample size)
        # When a player has few surface matches, lean on the overall ELO instead
        _SURF_CONF_CAP = 30  # matches needed for full surface ELO weight
        w_surf_conf = min(w_surf_count, _SURF_CONF_CAP) / _SURF_CONF_CAP
        l_surf_conf = min(l_surf_count, _SURF_CONF_CAP) / _SURF_CONF_CAP
        w_blended_se = w_surf_conf * w_se + (1 - w_surf_conf) * w_elo
        l_blended_se = l_surf_conf * l_se + (1 - l_surf_conf) * l_elo

        return {
            'winner_elo': w_elo, 'loser_elo': l_elo,
            'winner_surface_elo': w_se, 'loser_surface_elo': l_se,
            'winner_blended_surface_elo': w_blended_se, 'loser_blended_surface_elo': l_blended_se,
            'winner_surface_matches': w_surf_count, 'loser_surface_matches': l_surf_count,
            'winner_h2h_wins':   self._h2h[pw]['wins'],
            'winner_h2h_losses': self._h2h[pw]['losses'],
            'loser_h2h_wins':    self._h2h[pl]['wins'],
            'loser_h2h_losses':  self._h2h[pl]['losses'],
            'winner_recent_form': w_form, 'loser_recent_form': l_form,
            'winner_total_matches': self._total_matches[winner_id],
            'loser_total_matches':  self._total_matches[loser_id],
            'winner_win_streak':  self._win_streaks[winner_id],
            'winner_loss_streak': self._loss_streaks[winner_id],
            'loser_win_streak':   self._win_streaks[loser_id],
            'loser_loss_streak':  self._loss_streaks[loser_id],
            'winner_surface_win_rate': w_sfr, 'loser_surface_win_rate': l_sfr,
            'winner_days_since_last_match': w_days, 'loser_days_since_last_match': l_days,
            'winner_ace_rate': w_ace, 'loser_ace_rate': l_ace,
            'winner_df_rate': w_df, 'loser_df_rate': l_df,
            'winner_first_serve_pct': w_fsp, 'loser_first_serve_pct': l_fsp,
            'winner_first_serve_won_pct': w_fsw, 'loser_first_serve_won_pct': l_fsw,
            'winner_bp_conversion_pct': w_bpc, 'loser_bp_conversion_pct': l_bpc,
        }

    def _update_state(self, winner_id, loser_id, surface, match_date=None, row=None):
        """Update all state after a match result is known."""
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

        # Store estimated birth year so we can compute age at prediction time
        if row is not None and match_date is not None:
            w_age = getattr(row, 'winner_age', None)
            l_age = getattr(row, 'loser_age',  None)
            match_year = match_date.year + match_date.timetuple().tm_yday / 365.25
            if w_age is not None and pd.notna(w_age):
                self._birth_year[winner_id] = match_year - float(w_age)
            if l_age is not None and pd.notna(l_age):
                self._birth_year[loser_id] = match_year - float(l_age)

        if row is not None:
            # Career stats — update winner
            w_ace = getattr(row, 'w_ace', None)
            w_svpt = getattr(row, 'w_svpt', None)
            if w_ace is not None and pd.notna(w_ace) and w_svpt is not None and pd.notna(w_svpt):
                ws = self._career_stats[winner_id]
                ws['aces']             += _safe_stat(w_ace)
                ws['double_faults']    += _safe_stat(getattr(row, 'w_df', None))
                ws['serve_points']     += _safe_stat(w_svpt)
                ws['first_serve_in']   += _safe_stat(getattr(row, 'w_1stIn', None))
                ws['first_serve_won']  += _safe_stat(getattr(row, 'w_1stWon', None))
                ws['second_serve_won'] += _safe_stat(getattr(row, 'w_2ndWon', None))
                ws['service_games']    += _safe_stat(getattr(row, 'w_SvGms', None))
                ws['bp_saved']         += _safe_stat(getattr(row, 'w_bpSaved', None))
                ws['bp_faced']         += _safe_stat(getattr(row, 'w_bpFaced', None))
                ws['matches_with_stats'] += 1

            # Career stats — update loser
            l_ace = getattr(row, 'l_ace', None)
            l_svpt = getattr(row, 'l_svpt', None)
            if l_ace is not None and pd.notna(l_ace) and l_svpt is not None and pd.notna(l_svpt):
                ls = self._career_stats[loser_id]
                ls['aces']             += _safe_stat(l_ace)
                ls['double_faults']    += _safe_stat(getattr(row, 'l_df', None))
                ls['serve_points']     += _safe_stat(l_svpt)
                ls['first_serve_in']   += _safe_stat(getattr(row, 'l_1stIn', None))
                ls['first_serve_won']  += _safe_stat(getattr(row, 'l_1stWon', None))
                ls['second_serve_won'] += _safe_stat(getattr(row, 'l_2ndWon', None))
                ls['service_games']    += _safe_stat(getattr(row, 'l_SvGms', None))
                ls['bp_saved']         += _safe_stat(getattr(row, 'l_bpSaved', None))
                ls['bp_faced']         += _safe_stat(getattr(row, 'l_bpFaced', None))
                ls['matches_with_stats'] += 1

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    def fit_transform(self, df: pd.DataFrame,
                      filter_early_matches: bool = True,
                      warmup_years: int = 2) -> pd.DataFrame:
        """
        Process the full historical dataset in a SINGLE PASS and return it with all
        features attached.  Also updates internal state so transform() can be called
        immediately afterwards for fast single-match prediction.

        Args:
            df: Cleaned match DataFrame (winner_id, loser_id, surface, tourney_date …)
            filter_early_matches: Remove warmup-period rows AFTER feature calculation
            warmup_years: Number of years to use purely for warmup (ELO/form priming)

        Returns:
            DataFrame with all engineered feature columns appended
        """
        print("\n" + "="*50)
        print("FEATURE ENGINEERING  (single pass)")
        print("="*50 + "\n")

        df = df.copy()
        df['tourney_date'] = pd.to_datetime(df['tourney_date'])
        df = df.sort_values('tourney_date').reset_index(drop=True)
        print(f"Processing {len(df):,} matches in one pass …\n")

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
            min_yr = int(df['_year'].min())
            cutoff  = min_yr + warmup_years
            before  = len(df)
            df = df[df['_year'] > cutoff].copy().drop('_year', axis=1)
            print(f"Filtered out {before - len(df):,} warmup rows (≤{cutoff}); "
                  f"{len(df):,} matches remain from {cutoff + 1}")

        df = df.reset_index(drop=True)
        print("\n" + "="*50)
        print("FEATURE ENGINEERING COMPLETE")
        print("="*50 + "\n")
        return df

    def transform(self, match_df: pd.DataFrame) -> pd.DataFrame:
        """
        Compute features for upcoming matches using the state built by fit_transform.

        This is O(1) per match — no historical replay needed.  Load the saved engine
        with TennisFeatureEngine.load() and call this directly.

        Args:
            match_df: DataFrame with columns winner_id, loser_id, surface, tourney_date.
                      (Use player1 as winner_id, player2 as loser_id — actual outcome unknown.)

        Returns:
            Copy of match_df with all feature columns appended
        """
        match_df = match_df.copy()
        match_df['tourney_date'] = pd.to_datetime(match_df['tourney_date'])

        feature_rows = [
            self._get_features(row.winner_id, row.loser_id, row.surface, row.tourney_date)
            for row in match_df.itertuples(index=False)
        ]
        feat_df = pd.DataFrame(feature_rows, index=match_df.index)
        result = pd.concat([match_df, feat_df], axis=1)

        # Inject age columns if not already present — computed from stored birth years
        # so transform_for_classification can produce a valid age_diff feature.
        # Guard with getattr for backward compatibility with engines saved before
        # the _birth_year attribute was added.  Only inject when birth_years is
        # populated; otherwise leave the column absent so transform_for_classification
        # falls through to its age_diff=0 fallback cleanly.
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
        """Current ELO (overall or surface-specific) for a player."""
        if surface:
            surf = normalize_surface(surface)
            if surf in ('Hard', 'Clay', 'Grass'):
                return self._elo.get_surface_elo(player_id, surf)
        return self._elo.get_elo(player_id)

    def get_player_age(self, player_id, as_of_date=None) -> Optional[float]:
        """
        Return estimated current age for a player, or None if unknown.
        Computed from the birth year derived during fit_transform.
        """
        birth_year = getattr(self, '_birth_year', {}).get(player_id)
        if birth_year is None:
            return None
        if as_of_date is None:
            from datetime import date as _date
            as_of_date = _date.today()
        if hasattr(as_of_date, 'timetuple'):
            current_year = as_of_date.year + as_of_date.timetuple().tm_yday / 365.25
        else:
            import datetime
            d = pd.Timestamp(as_of_date).date()
            current_year = d.year + d.timetuple().tm_yday / 365.25
        return current_year - birth_year

    def save(self, path: str):
        """Pickle the entire engine state for fast future predictions."""
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        with open(path, 'wb') as f:
            pickle.dump(self, f)
        print(f"Feature engine saved → {path}")

    @classmethod
    def load(cls, path: str) -> 'TennisFeatureEngine':
        """Load a pickled engine state."""
        with open(path, 'rb') as f:
            engine = pickle.load(f)
        return engine


# ---------------------------------------------------------------------------
# Legacy free-function API (thin wrappers around TennisFeatureEngine)
# ---------------------------------------------------------------------------

def engineer_features(df: pd.DataFrame,
                      filter_early_matches: bool = True,
                      warmup_years: int = 2) -> pd.DataFrame:
    """Legacy entry-point.  Delegates to TennisFeatureEngine.fit_transform()."""
    engine = TennisFeatureEngine()
    return engine.fit_transform(df, filter_early_matches=filter_early_matches,
                                warmup_years=warmup_years)


def calculate_elo_features(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    engine = TennisFeatureEngine()
    df = df.copy()
    df['tourney_date'] = pd.to_datetime(df['tourney_date'])
    df = df.sort_values('tourney_date').reset_index(drop=True)
    rows = [engine._get_features(r.winner_id, r.loser_id, r.surface, r.tourney_date)
            for r in df.itertuples(index=False)]
    # Only keep ELO columns so we don't accidentally clobber other features
    feat_df = pd.DataFrame(rows, index=df.index)
    elo_cols = ['winner_elo', 'loser_elo', 'winner_surface_elo', 'loser_surface_elo']
    for col in elo_cols:
        df[col] = feat_df[col].values
        engine._update_state(df.loc[0, 'winner_id'], df.loc[0, 'loser_id'],
                             df.loc[0, 'surface'], df.loc[0, 'tourney_date'])
    return df


def calculate_head_to_head(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


def calculate_recent_form(df: pd.DataFrame, window: int = 50) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


def calculate_total_matches(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


def calculate_win_streaks(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


def calculate_surface_win_rate(df: pd.DataFrame, window: int = 20) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


def calculate_days_since_last_match(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


def calculate_career_statistics(df: pd.DataFrame) -> pd.DataFrame:
    """Legacy stub — use TennisFeatureEngine for new code."""
    return engineer_features(df, filter_early_matches=False)


if __name__ == "__main__":
    import sys
    sys.path.insert(0, '.')
    from data_loader import load_all_atp_data
    from data_cleaning import clean_atp_data

    df_raw = load_all_atp_data(1981, 2024)
    df_clean = clean_atp_data(df_raw)

    engine = TennisFeatureEngine()
    df_features = engine.fit_transform(df_clean)
    engine.save("models/feature_engine.pkl")

    df_features.to_csv("data/processed/atp_matches_with_features.csv", index=False)
    print(f"Saved features for {len(df_features):,} matches")
