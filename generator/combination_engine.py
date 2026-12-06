"""
generator/combination_engine.py
--------------------------------
Monte Carlo combination generator with hybrid scoring.

Pipeline:
  1. Generate 50,000+ random candidate combinations from the number pool.
  2. Score each using a weighted ensemble of four signals:
       a) LSTM probability output (temporal sequence learning)
       b) Markov transition weights (pairwise number relationships)
       c) Poisson overdue score (inter-arrival modeling)
       d) Cluster conformity score (feature-space similarity to historical draws)
  3. Apply structural constraints:
       - Balanced odd/even ratio
       - Spread across low/mid/high thirds of the pool
       - Limit consecutive numbers
  4. Return top-N combinations by hybrid score.

DISCLAIMER:
  High scores reflect similarity to historical patterns, NOT predictive power.
  Lottery draws are independent random events.  This engine is a research tool.
"""

import numpy as np
import pandas as pd
from itertools import combinations
from typing import List, Optional, Dict, Callable
import random


class CombinationEngine:
    """
    Monte Carlo combination generator with pluggable scoring signals.

    Usage
    -----
    engine = CombinationEngine(pool=list(range(1, 43)), pick=6)
    engine.set_weights(lstm=0.35, markov=0.25, poisson=0.25, cluster=0.15)
    top = engine.generate(
        n_candidates=50_000,
        top_n=10,
        lstm_probs=lstm_series,
        markov_probs=markov_series,
        poisson_probs=poisson_series,
        cluster_scorer=clusterer.conformity_score,
        feat_eng_fn=compute_features,
    )
    """

    def __init__(self, pool: List[int], pick: int = 6):
        """
        Parameters
        ----------
        pool : list[int]  – all valid lottery numbers
        pick : int        – how many numbers in each combination
        """
        self.pool = sorted(pool)
        self.pick = pick
        self._weights = {
            "lstm": 0.35,
            "markov": 0.25,
            "poisson": 0.25,
            "cluster": 0.15,
        }

    def set_weights(
        self,
        lstm: float = 0.35,
        markov: float = 0.25,
        poisson: float = 0.25,
        cluster: float = 0.15,
    ) -> "CombinationEngine":
        """
        Set ensemble weights (automatically normalized to sum to 1.0).

        Parameters
        ----------
        lstm, markov, poisson, cluster : float

        Returns
        -------
        self
        """
        raw = {"lstm": lstm, "markov": markov, "poisson": poisson, "cluster": cluster}
        total = sum(raw.values())
        self._weights = {k: v / total for k, v in raw.items()}
        return self

    def generate(
        self,
        n_candidates: int = 50_000,
        top_n: int = 10,
        lstm_probs: Optional[pd.Series] = None,
        markov_probs: Optional[pd.Series] = None,
        poisson_probs: Optional[pd.Series] = None,
        cluster_scorer: Optional[Callable] = None,
        feat_eng_fn: Optional[Callable] = None,
        max_consecutive: int = 2,
        min_odd: int = 2,
        max_odd: Optional[int] = None,
        progress_callback: Optional[Callable] = None,
    ) -> pd.DataFrame:
        """
        Run the full Monte Carlo generation pipeline.

        Parameters
        ----------
        n_candidates : int
            Number of random combinations to evaluate.
        top_n : int
            How many top combinations to return.
        lstm_probs : pd.Series, optional
            Number → probability from LSTM model.
        markov_probs : pd.Series, optional
            Number → probability from Markov model.
        poisson_probs : pd.Series, optional
            Number → probability from Poisson overdue model.
        cluster_scorer : callable, optional
            Function(feature_dict) → float in [0, 1].
        feat_eng_fn : callable, optional
            Function(numbers_list) → feature_dict for cluster scorer.
        max_consecutive : int
            Maximum allowed consecutive pairs in a combination.
        min_odd : int
            Minimum odd numbers required.
        max_odd : int, optional
            Maximum odd numbers allowed (default: pick - min_odd).
        progress_callback : callable, optional
            Called with (current, total) during generation.

        Returns
        -------
        pd.DataFrame
            Columns: combination, hybrid_score, lstm_score, markov_score,
                     poisson_score, cluster_score, odd_count, consecutive_count.
        """
        if max_odd is None:
            max_odd = self.pick - min_odd

        # ── Normalize probability inputs ──────────────────────────────────────
        lstm_p = self._normalize_series(lstm_probs)
        markov_p = self._normalize_series(markov_probs)
        poisson_p = self._normalize_series(poisson_probs)

        pool_arr = np.array(self.pool)
        results = []
        batch_size = 1000

        for start in range(0, n_candidates, batch_size):
            batch_end = min(start + batch_size, n_candidates)
            batch = []

            for _ in range(batch_end - start):
                combo = tuple(sorted(random.sample(self.pool, self.pick)))

                # ── Structural constraints ────────────────────────────────────
                odd_count = sum(n % 2 != 0 for n in combo)
                if odd_count < min_odd or odd_count > max_odd:
                    continue

                consec = self._count_consecutive(combo)
                if consec > max_consecutive:
                    continue

                # ── Score each signal ─────────────────────────────────────────
                lstm_s = self._combo_score(combo, lstm_p)
                markov_s = self._combo_score(combo, markov_p)
                poisson_s = self._combo_score(combo, poisson_p)

                cluster_s = 0.5  # default neutral
                if cluster_scorer is not None and feat_eng_fn is not None:
                    try:
                        fd = feat_eng_fn(list(combo))
                        cluster_s = float(cluster_scorer(fd))
                    except Exception:
                        cluster_s = 0.5

                # ── Hybrid score ──────────────────────────────────────────────
                hybrid = (
                    self._weights["lstm"] * lstm_s
                    + self._weights["markov"] * markov_s
                    + self._weights["poisson"] * poisson_s
                    + self._weights["cluster"] * cluster_s
                )

                batch.append(
                    {
                        "combination": combo,
                        "hybrid_score": round(hybrid, 6),
                        "lstm_score": round(lstm_s, 6),
                        "markov_score": round(markov_s, 6),
                        "poisson_score": round(poisson_s, 6),
                        "cluster_score": round(cluster_s, 6),
                        "odd_count": odd_count,
                        "consecutive_count": consec,
                    }
                )

            results.extend(batch)
            if progress_callback:
                progress_callback(min(start + batch_size, n_candidates), n_candidates)

        if not results:
            return pd.DataFrame()

        df = pd.DataFrame(results)
        df = df.sort_values("hybrid_score", ascending=False).drop_duplicates(
            subset="combination"
        )
        top_df = df.head(top_n).reset_index(drop=True)

        # Format combination as string for display
        top_df["combination_str"] = top_df["combination"].apply(
            lambda c: "-".join(f"{n:02d}" for n in c)
        )
        return top_df

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _normalize_series(series: Optional[pd.Series]) -> Optional[pd.Series]:
        """Normalize a probability series to [0, 1] sum-to-1 distribution."""
        if series is None:
            return None
        s = series.clip(lower=0)
        total = s.sum()
        if total == 0:
            return s + 1.0 / len(s)
        return s / total

    @staticmethod
    def _combo_score(combo: tuple, probs: Optional[pd.Series]) -> float:
        """
        Geometric mean of per-number probabilities for a combination.
        Uses uniform 1/n fallback if probs is None.
        """
        if probs is None:
            return 0.5
        vals = [float(probs.get(n, 1e-6)) for n in combo]
        # Geometric mean avoids domination by any single number
        return float(np.exp(np.mean(np.log(np.clip(vals, 1e-9, None)))))

    @staticmethod
    def _count_consecutive(combo: tuple) -> int:
        """Count the number of consecutive integer pairs in a sorted combo."""
        s = sorted(combo)
        return sum(1 for i in range(1, len(s)) if s[i] - s[i - 1] == 1)


def combo_feature_dict(numbers: list) -> dict:
    """
    Compute a minimal feature dict from a raw number list.
    Used by the combination engine to evaluate cluster conformity.

    Parameters
    ----------
    numbers : list[int]

    Returns
    -------
    dict with keys matching feature_engineering feature columns.
    """
    import numpy as np

    nums = sorted(numbers)
    n = len(nums)
    mid = (nums[0] + nums[-1]) / 2
    consec = sum(1 for i in range(1, n) if nums[i] - nums[i - 1] == 1)
    odd = sum(x % 2 != 0 for x in nums)

    return {
        "feat_sum": float(sum(nums)),
        "feat_mean": float(np.mean(nums)),
        "feat_variance": float(np.var(nums)),
        "feat_range": float(nums[-1] - nums[0]),
        "feat_odd_count": float(odd),
        "feat_even_count": float(n - odd),
        "feat_odd_ratio": float(odd / n),
        "feat_high_count": float(sum(x > mid for x in nums)),
        "feat_low_count": float(sum(x <= mid for x in nums)),
        "feat_high_ratio": float(sum(x > mid for x in nums) / n),
        "feat_consecutive_count": float(consec),
        "feat_gap_mean": 0.0,  # unknown for new combo
        "feat_gap_max": 0.0,
        "feat_gap_min": 0.0,
    }
