"""
data/cleaner.py
---------------
Post-load cleaning: sorting, filtering by game, date-range slicing,
and basic integrity checks.

DISCLAIMER: Lottery outcomes are random. This module handles data hygiene only.
"""

import pandas as pd
from typing import Optional, Tuple


def filter_by_game(df: pd.DataFrame, game_name: str) -> pd.DataFrame:
    """
    Return only draws belonging to the specified game.

    Parameters
    ----------
    df : pd.DataFrame
    game_name : str

    Returns
    -------
    pd.DataFrame
    """
    mask = df["game_name"].str.lower() == game_name.lower()
    return df[mask].copy().reset_index(drop=True)


def filter_by_date_range(
    df: pd.DataFrame,
    start_date: Optional[str] = None,
    end_date: Optional[str] = None,
) -> pd.DataFrame:
    """
    Slice draws within [start_date, end_date] (both inclusive).

    Parameters
    ----------
    df : pd.DataFrame
    start_date : str, optional  – ISO date string, e.g. "2020-01-01"
    end_date   : str, optional  – ISO date string, e.g. "2024-12-31"

    Returns
    -------
    pd.DataFrame
    """
    mask = pd.Series([True] * len(df), index=df.index)

    if start_date:
        mask &= df["draw_date"] >= pd.to_datetime(start_date)
    if end_date:
        mask &= df["draw_date"] <= pd.to_datetime(end_date)

    return df[mask].copy().reset_index(drop=True)


def split_train_test(
    df: pd.DataFrame, train_ratio: float = 0.8
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Chronological train/test split (no shuffle).

    Parameters
    ----------
    df : pd.DataFrame
        Must be sorted by draw_date ascending.
    train_ratio : float
        Fraction of earliest draws to use for training.

    Returns
    -------
    train_df, test_df : Tuple[pd.DataFrame, pd.DataFrame]
    """
    if not 0 < train_ratio < 1:
        raise ValueError("train_ratio must be strictly between 0 and 1.")

    n_train = int(len(df) * train_ratio)
    train_df = df.iloc[:n_train].copy().reset_index(drop=True)
    test_df = df.iloc[n_train:].copy().reset_index(drop=True)
    return train_df, test_df


def integrity_report(df: pd.DataFrame) -> dict:
    """
    Return a summary dict for display in the UI.

    Returns
    -------
    dict with keys: total_draws, date_range, games, avg_numbers_per_draw,
                    missing_values
    """
    if df.empty:
        return {"error": "Empty dataset."}

    all_nums = [n for lst in df["numbers_list"] for n in lst]
    return {
        "total_draws": len(df),
        "date_range": (
            df["draw_date"].min().strftime("%Y-%m-%d"),
            df["draw_date"].max().strftime("%Y-%m-%d"),
        ),
        "games": df["game_name"].nunique(),
        "avg_numbers_per_draw": round(
            df["numbers_list"].apply(len).mean(), 2
        ),
        "number_pool_min": min(all_nums),
        "number_pool_max": max(all_nums),
        "missing_values": int(df.isnull().sum().sum()),
    }
