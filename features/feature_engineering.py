"""
features/feature_engineering.py
--------------------------------
Derives rich statistical features per draw for use in ML models,
clustering, and the hybrid scoring system.

Features computed:
    sum, mean, variance, range, odd_count, even_count, odd_ratio,
    high_count (> midpoint), low_count, consecutive_count,
    plus per-number "gap since last appearance" statistics.

DISCLAIMER: Features describe historical patterns only.
They do NOT confer predictive power over a truly random process.
"""

import pandas as pd
import numpy as np
from typing import List, Optional


def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Compute draw-level statistical features and attach them as new columns.

    Parameters
    ----------
    df : pd.DataFrame
        Must contain 'numbers_list' column (list of sorted ints per row).

    Returns
    -------
    pd.DataFrame
        Original DataFrame with additional feature columns appended.
    """
    df = df.copy()

    nums = df["numbers_list"]

    # ── Basic arithmetic features ─────────────────────────────────────────────
    df["feat_sum"] = nums.apply(sum)
    df["feat_mean"] = nums.apply(np.mean)
    df["feat_variance"] = nums.apply(np.var)
    df["feat_range"] = nums.apply(lambda x: max(x) - min(x))

    # ── Parity features ───────────────────────────────────────────────────────
    df["feat_odd_count"] = nums.apply(lambda x: sum(n % 2 != 0 for n in x))
    df["feat_even_count"] = nums.apply(lambda x: sum(n % 2 == 0 for n in x))
    df["feat_odd_ratio"] = df["feat_odd_count"] / nums.apply(len)

    # ── High / Low split (using midpoint of each draw's pool) ─────────────────
    def _high_low(nums_row):
        mid = (min(nums_row) + max(nums_row)) / 2
        high = sum(n > mid for n in nums_row)
        low = sum(n <= mid for n in nums_row)
        return high, low

    df[["feat_high_count", "feat_low_count"]] = pd.DataFrame(
        nums.apply(_high_low).tolist(), index=df.index
    )
    df["feat_high_ratio"] = df["feat_high_count"] / nums.apply(len)

    # ── Consecutive number count ──────────────────────────────────────────────
    def _consecutive_count(nums_row):
        """Count how many numbers have an immediate predecessor in the same draw."""
        s = sorted(nums_row)
        return sum(1 for i in range(1, len(s)) if s[i] - s[i - 1] == 1)

    df["feat_consecutive_count"] = nums.apply(_consecutive_count)

    # ── Gap features: per-number gap since last appearance ────────────────────
    df = _add_gap_features(df)

    return df


def _add_gap_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    For each draw, compute:
        gap_mean  – average draws-since-last-seen across its numbers
        gap_max   – maximum draws-since-last-seen (most "overdue" number)
        gap_min   – minimum draws-since-last-seen

    Numbers never seen before receive a gap equal to the current row index + 1.
    """
    df = df.copy()
    last_seen: dict = {}  # {number: last row index it appeared}

    gap_means, gap_maxes, gap_mins = [], [], []

    for idx, row in df.iterrows():
        gaps = []
        for n in row["numbers_list"]:
            if n in last_seen:
                gaps.append(idx - last_seen[n])
            else:
                # Treat first appearance as "gap = idx + 1" (never seen before)
                gaps.append(idx + 1)
            last_seen[n] = idx

        gap_means.append(float(np.mean(gaps)))
        gap_maxes.append(float(max(gaps)))
        gap_mins.append(float(min(gaps)))

    df["feat_gap_mean"] = gap_means
    df["feat_gap_max"] = gap_maxes
    df["feat_gap_min"] = gap_mins

    return df


def get_feature_columns() -> List[str]:
    """Return the canonical list of feature column names."""
    return [
        "feat_sum",
        "feat_mean",
        "feat_variance",
        "feat_range",
        "feat_odd_count",
        "feat_even_count",
        "feat_odd_ratio",
        "feat_high_count",
        "feat_low_count",
        "feat_high_ratio",
        "feat_consecutive_count",
        "feat_gap_mean",
        "feat_gap_max",
        "feat_gap_min",
    ]


def compute_number_frequencies(df: pd.DataFrame, pool: Optional[list] = None) -> pd.Series:
    """
    Compute the raw appearance frequency of each number across all draws.

    Parameters
    ----------
    df : pd.DataFrame
    pool : list, optional
        Full list of possible numbers. If None, derived from data.

    Returns
    -------
    pd.Series
        Index = number, values = count of appearances.
    """
    all_nums = [n for lst in df["numbers_list"] for n in lst]
    freq = pd.Series(all_nums).value_counts().sort_index()

    if pool is not None:
        freq = freq.reindex(pool, fill_value=0)

    return freq


def compute_gap_per_number(df: pd.DataFrame, pool: Optional[list] = None) -> pd.Series:
    """
    Compute the number of draws since each number last appeared
    (used for Poisson overdue scoring).

    Parameters
    ----------
    df : pd.DataFrame  – sorted chronologically
    pool : list, optional

    Returns
    -------
    pd.Series
        Index = number, value = draws since last seen
        (len(df) if never appeared).
    """
    n_draws = len(df)
    last_seen = {}
    for idx, row in df.iterrows():
        for n in row["numbers_list"]:
            last_seen[n] = idx

    if pool is None:
        all_nums = sorted({n for lst in df["numbers_list"] for n in lst})
        pool = all_nums

    gaps = {}
    for n in pool:
        if n in last_seen:
            gaps[n] = (n_draws - 1) - last_seen[n]
        else:
            gaps[n] = n_draws  # never appeared

    return pd.Series(gaps).sort_index()
