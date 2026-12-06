"""
models/poisson_model.py
-----------------------
Poisson-based inter-arrival model for lottery numbers.

Rationale:
  If we naively model each number's appearances as a Poisson process with
  rate λ = (total appearances / total draws), we can compute the probability
  that a number has NOT appeared for k draws (the "overdue probability").
  A higher overdue score means the number has been absent longer than its
  expected interval.

Limitation:
  Real lottery numbers have no memory.  An "overdue" number is no more likely
  to appear next than any other number.  This score is for research exploration.

DISCLAIMER: This does NOT predict future outcomes.
"""

import numpy as np
import pandas as pd
from scipy.stats import poisson
from features.feature_engineering import compute_number_frequencies, compute_gap_per_number
from typing import List, Optional


class PoissonModel:
    """
    Models per-number arrival rates using a Poisson process assumption.

    Usage
    -----
    pm = PoissonModel()
    pm.fit(df, pool=list(range(1, 43)))
    scores = pm.overdue_scores()
    """

    def __init__(self):
        self._rates: Optional[pd.Series] = None
        self._gaps: Optional[pd.Series] = None
        self._n_draws: int = 0
        self._is_fitted = False

    def fit(self, df: pd.DataFrame, pool: List[int]) -> "PoissonModel":
        """
        Compute Poisson rates and current gaps for all numbers.

        Parameters
        ----------
        df : pd.DataFrame  – sorted chronologically
        pool : list[int]

        Returns
        -------
        self
        """
        self._n_draws = len(df)
        freq = compute_number_frequencies(df, pool)
        # λ = expected appearances per draw
        self._rates = (freq / self._n_draws).clip(lower=1e-6)
        self._gaps = compute_gap_per_number(df, pool)
        self._is_fitted = True
        return self

    def overdue_scores(self) -> pd.Series:
        """
        Compute overdue probability for each number.

        P(number absent for k draws | λ) = e^(-λ * k)
        "Overdue score" = 1 - P(no appearance in k draws) = 1 - e^(-λk)

        High score → number has been absent longer than typical.
        Score is in [0, 1].

        Returns
        -------
        pd.Series  – index = number, values = overdue score in [0, 1]
        """
        self._check_fitted()
        scores = {}
        for num in self._rates.index:
            lam = self._rates[num]
            k = self._gaps[num]
            # Probability of NOT seeing this number in k draws
            prob_absent = np.exp(-lam * k)
            scores[num] = float(1.0 - prob_absent)
        series = pd.Series(scores).sort_index()
        return series

    def probability_distribution(self) -> pd.Series:
        """
        Return a normalized probability distribution derived from overdue scores.
        Suitable for weighting in the hybrid scoring system.

        Returns
        -------
        pd.Series – sums to 1.0
        """
        scores = self.overdue_scores()
        total = scores.sum()
        if total == 0:
            return scores + (1.0 / len(scores))
        return (scores / total)

    def _check_fitted(self):
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before using this method.")
