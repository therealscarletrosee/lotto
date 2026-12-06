"""
analytics/hot_cold.py
---------------------
Hot & Cold number analysis for lottery draws.

Definitions:
  HOT   — numbers appearing MORE frequently than expected in recent draws
  COLD  — numbers appearing LESS frequently (or not at all) recently
  OVERDUE — ranked by draws since last appearance (longest absence = most overdue)

None of these predict future results. They describe recent historical patterns.
"""

import pandas as pd
import numpy as np
from typing import List, Optional


def compute_hot_cold(
    df: pd.DataFrame,
    pool: List[int],
    window: int = 10,
) -> pd.DataFrame:
    """
    Compute hot/cold status for each number over the last `window` draws.

    Parameters
    ----------
    df : pd.DataFrame  – sorted chronologically, with numbers_list column
    pool : list[int]   – all valid numbers
    window : int       – number of recent draws to analyze

    Returns
    -------
    pd.DataFrame with columns:
        number, recent_count, all_time_count, expected_rate,
        hot_cold_score, status (Hot/Warm/Cold/Frozen)
    """
    total_draws = len(df)
    recent_df = df.tail(window)

    # Count appearances in recent window
    recent_nums = [n for lst in recent_df["numbers_list"] for n in lst]
    recent_counts = pd.Series(recent_nums).value_counts()

    # Count appearances all time
    all_nums = [n for lst in df["numbers_list"] for n in lst]
    all_counts = pd.Series(all_nums).value_counts()

    # Numbers per draw (pick size)
    pick = df["numbers_list"].apply(len).mode()[0]
    expected_per_window = (pick / len(pool)) * window

    rows = []
    for n in pool:
        rc = int(recent_counts.get(n, 0))
        ac = int(all_counts.get(n, 0))

        # Score: how many standard deviations above/below expected
        # Using Poisson approximation: σ = sqrt(λ)
        lam = expected_per_window
        sigma = max(np.sqrt(lam), 0.5)
        score = (rc - lam) / sigma

        if score >= 1.5:
            status = "🔥 Hot"
        elif score >= 0.3:
            status = "♨️ Warm"
        elif score >= -0.5:
            status = "❄️ Cool"
        elif rc == 0:
            status = "🧊 Frozen"
        else:
            status = "🌨️ Cold"

        rows.append({
            "number": n,
            "recent_count": rc,
            "all_time_count": ac,
            "expected_rate": round(expected_per_window, 2),
            "hot_cold_score": round(score, 3),
            "status": status,
        })

    return pd.DataFrame(rows).sort_values("hot_cold_score", ascending=False).reset_index(drop=True)


def compute_cold_streak(
    df: pd.DataFrame,
    pool: List[int],
) -> pd.DataFrame:
    """
    Rank ALL numbers by how many draws they've been absent.
    The number with the highest absence streak is ranked #1.

    Parameters
    ----------
    df : pd.DataFrame  – sorted chronologically
    pool : list[int]

    Returns
    -------
    pd.DataFrame with columns:
        rank, number, draws_absent, last_seen_date, last_seen_draw_no,
        all_time_appearances, absence_label
    """
    n_draws = len(df)
    last_seen_idx = {}
    last_seen_date = {}
    all_time = {}

    for idx, row in df.iterrows():
        for n in row["numbers_list"]:
            last_seen_idx[n] = idx
            last_seen_date[n] = row["draw_date"]
            all_time[n] = all_time.get(n, 0) + 1

    rows = []
    for n in pool:
        if n in last_seen_idx:
            absent = (n_draws - 1) - last_seen_idx[n]
            last_date = last_seen_date[n].strftime("%Y-%m-%d")
            last_draw_no = last_seen_idx[n] + 1
        else:
            absent = n_draws  # never appeared
            last_date = "Never"
            last_draw_no = 0

        appearances = all_time.get(n, 0)

        # Absence label
        if absent == 0:
            label = "Drew last draw"
        elif absent == 1:
            label = "1 draw ago"
        elif absent <= 3:
            label = f"{absent} draws ago (recent)"
        elif absent <= 8:
            label = f"{absent} draws ago (moderate)"
        elif absent <= 15:
            label = f"{absent} draws ago (long gap)"
        else:
            label = f"{absent} draws ago ⚠️ very overdue"

        rows.append({
            "number": n,
            "draws_absent": absent,
            "last_seen_date": last_date,
            "last_seen_draw_no": last_draw_no,
            "all_time_appearances": appearances,
            "absence_label": label,
        })

    result = (
        pd.DataFrame(rows)
        .sort_values("draws_absent", ascending=False)
        .reset_index(drop=True)
    )
    result.index += 1
    result.index.name = "rank"
    return result


def compute_frequency_timeline(
    df: pd.DataFrame,
    pool: List[int],
    rolling_window: int = 10,
) -> pd.DataFrame:
    """
    Build a timeline showing rolling frequency of each number over time.
    Used for the trend chart.

    Returns
    -------
    pd.DataFrame  – rows = draws, columns = numbers, values = rolling count
    """
    # Binary presence matrix
    presence = pd.DataFrame(0, index=df.index, columns=pool)
    for idx, row in df.iterrows():
        for n in row["numbers_list"]:
            if n in presence.columns:
                presence.loc[idx, n] = 1

    presence.index = df["draw_date"].values
    rolling = presence.rolling(window=rolling_window, min_periods=1).sum()
    return rolling
