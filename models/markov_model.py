"""
models/markov_model.py
----------------------
First- and N-th order Markov chain models for lottery number transitions.

Why Markov chains?
  They capture sequential dependencies between numbers within and across draws.
  The transition matrix encodes how frequently number A is followed by number B,
  which can surface non-random-looking patterns in historical data.

IMPORTANT LIMITATION:
  True lottery draws are statistically independent. Any apparent Markov
  structure reflects sampling noise in historical data, not real dependencies.
  This model is a research tool, not a prediction engine.
"""

import numpy as np
import pandas as pd
from typing import Optional


class MarkovModel:
    """
    N-th order Markov transition model over lottery numbers.

    Usage
    -----
    model = MarkovModel(order=1)
    model.fit(df)
    probs = model.transition_probabilities(seed_numbers=[3, 15])
    """

    def __init__(self, order: int = 1):
        """
        Parameters
        ----------
        order : int
            Markov order (1 = first-order, 2 = second-order, etc.).
            Higher orders capture longer-range dependencies but require
            exponentially more data.
        """
        if order < 1:
            raise ValueError("Markov order must be >= 1.")
        self.order = order
        self._transition_counts: dict = {}
        self._pool: list = []
        self._is_fitted = False

    def fit(self, df: pd.DataFrame) -> "MarkovModel":
        """
        Build transition count matrices from draw sequences.

        Transitions are counted within each draw (intra-draw) by treating
        the sorted number sequence as an ordered chain.  Cross-draw
        transitions (last number of draw T → first of draw T+1) are also
        included to capture temporal patterns.

        Parameters
        ----------
        df : pd.DataFrame
            Must contain 'numbers_list' column.

        Returns
        -------
        self
        """
        self._transition_counts = {}
        all_nums = sorted({n for lst in df["numbers_list"] for n in lst})
        self._pool = all_nums

        # Build one long sequence: concatenate all draws in time order
        sequence = []
        for nums in df["numbers_list"]:
            sequence.extend(sorted(nums))

        # Count N-gram transitions
        for i in range(len(sequence) - self.order):
            state = tuple(sequence[i : i + self.order])
            next_val = sequence[i + self.order]
            if state not in self._transition_counts:
                self._transition_counts[state] = {}
            self._transition_counts[state][next_val] = (
                self._transition_counts[state].get(next_val, 0) + 1
            )

        self._is_fitted = True
        return self

    def transition_probabilities(
        self, seed_numbers: Optional[list] = None
    ) -> pd.Series:
        """
        Compute a probability distribution over the number pool.

        If seed_numbers are provided and match a known N-gram state,
        the conditional distribution p(next | state) is returned.
        Otherwise, the marginal frequency distribution is returned.

        Parameters
        ----------
        seed_numbers : list, optional
            The last `order` numbers to condition on.

        Returns
        -------
        pd.Series
            Index = number, values = probability (sum to 1.0).
        """
        if not self._is_fitted:
            raise RuntimeError("Call .fit() before .transition_probabilities().")

        probs = pd.Series(0.0, index=self._pool)

        if seed_numbers and len(seed_numbers) >= self.order:
            state = tuple(sorted(seed_numbers[-self.order :]))
            counts = self._transition_counts.get(state, {})
            if counts:
                total = sum(counts.values())
                for num, cnt in counts.items():
                    if num in probs.index:
                        probs[num] = cnt / total
                if probs.sum() > 0:
                    return probs

        # Fallback: marginal distribution over all transitions
        marginal: dict = {}
        for state_counts in self._transition_counts.values():
            for num, cnt in state_counts.items():
                marginal[num] = marginal.get(num, 0) + cnt
        total = sum(marginal.values()) or 1
        for num, cnt in marginal.items():
            if num in probs.index:
                probs[num] = cnt / total

        # Normalize
        if probs.sum() > 0:
            probs /= probs.sum()

        return probs

    def get_transition_matrix(self) -> pd.DataFrame:
        """
        Return a first-order transition matrix as a readable DataFrame.

        Rows = from-number, Columns = to-number, values = probability.
        Only meaningful when order == 1.
        """
        if not self._is_fitted:
            raise RuntimeError("Call .fit() first.")

        pool = self._pool
        matrix = pd.DataFrame(0.0, index=pool, columns=pool)

        for state, counts in self._transition_counts.items():
            if len(state) == 1:
                from_num = state[0]
                total = sum(counts.values())
                for to_num, cnt in counts.items():
                    if to_num in pool:
                        matrix.loc[from_num, to_num] = cnt / total

        return matrix
