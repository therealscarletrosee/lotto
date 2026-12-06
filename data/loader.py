"""
data/loader.py
--------------
Handles CSV uploads and manual data entry.
Performs schema validation and deduplication.

DISCLAIMER: This system is for statistical research only.
Lottery outcomes are random and independent. No predictions here are reliable.
"""

import pandas as pd
import numpy as np
from io import StringIO
from datetime import datetime
from typing import Optional, Union


REQUIRED_COLUMNS = {"game_name", "draw_date", "numbers"}


def load_from_csv(file_content: Union[str, bytes]) -> pd.DataFrame:
    """
    Load lottery draw data from a CSV file.

    Expected CSV format:
        game_name, draw_date, numbers
        "Lotto 6/42", "2023-01-07", "3-15-22-31-38-42"

    Parameters
    ----------
    file_content : str or bytes
        Raw CSV content from file upload.

    Returns
    -------
    pd.DataFrame
        Validated and cleaned draw records.
    """
    if isinstance(file_content, bytes):
        file_content = file_content.decode("utf-8")

    df = pd.read_csv(StringIO(file_content))
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]

    missing = REQUIRED_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            f"CSV is missing required columns: {missing}. "
            f"Expected: {REQUIRED_COLUMNS}"
        )

    return _validate_and_parse(df)


def load_from_manual_entry(
    game_name: str,
    draw_date: str,
    numbers_str: str,
    existing_df: Optional[pd.DataFrame] = None,
) -> pd.DataFrame:
    """
    Parse a single manually entered draw and append to an existing DataFrame.

    Parameters
    ----------
    game_name : str
        Name of the lottery game (e.g. "Lotto 6/42").
    draw_date : str
        ISO-format date string (e.g. "2024-03-15").
    numbers_str : str
        Dash or comma-separated winning numbers (e.g. "3-15-22-31-38-42").
    existing_df : pd.DataFrame, optional
        Existing draws to append the new entry to.

    Returns
    -------
    pd.DataFrame
        Updated DataFrame with the new entry appended.
    """
    row = pd.DataFrame(
        [{"game_name": game_name, "draw_date": draw_date, "numbers": numbers_str}]
    )
    validated = _validate_and_parse(row)

    if existing_df is not None and not existing_df.empty:
        combined = pd.concat([existing_df, validated], ignore_index=True)
        combined = _deduplicate(combined)
        return combined.sort_values("draw_date").reset_index(drop=True)

    return validated


def _validate_and_parse(df: pd.DataFrame) -> pd.DataFrame:
    """
    Internal: parse dates, expand numbers, validate uniqueness/sorting.

    Parameters
    ----------
    df : pd.DataFrame

    Returns
    -------
    pd.DataFrame
        Cleaned DataFrame with parsed dates and validated number lists.
    """
    df = df.copy()

    # ── Parse dates ──────────────────────────────────────────────────────────
    df["draw_date"] = pd.to_datetime(df["draw_date"], errors="coerce")
    invalid_dates = df["draw_date"].isna().sum()
    if invalid_dates:
        raise ValueError(
            f"{invalid_dates} row(s) have unparseable draw_date values. "
            "Use ISO format: YYYY-MM-DD."
        )

    # ── Parse and validate numbers ────────────────────────────────────────────
    def _parse_numbers(raw):
        """Parse a dash- or comma-separated string of numbers into a sorted list."""
        sep = "-" if "-" in str(raw) else ","
        parts = str(raw).split(sep)
        nums = []
        for p in parts:
            p = p.strip()
            if not p.isdigit():
                raise ValueError(f"Non-numeric token in numbers field: '{p}'")
            nums.append(int(p))
        if len(nums) != len(set(nums)):
            raise ValueError(f"Duplicate numbers found in draw: {raw}")
        return sorted(nums)

    df["numbers_list"] = df["numbers"].apply(_parse_numbers)

    # ── Deduplicate ───────────────────────────────────────────────────────────
    df = _deduplicate(df)

    # ── Sort chronologically ──────────────────────────────────────────────────
    df = df.sort_values("draw_date").reset_index(drop=True)

    return df


def _deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Remove rows with duplicate (game_name, draw_date) pairs."""
    df = df.copy()
    df["_key"] = df["game_name"].str.lower() + "|" + df["draw_date"].astype(str)
    before = len(df)
    df = df.drop_duplicates(subset="_key")
    after = len(df)
    if before != after:
        print(f"[loader] Removed {before - after} duplicate draw(s).")
    df = df.drop(columns=["_key"])
    return df


def get_game_names(df: pd.DataFrame) -> list:
    """Return sorted list of unique game names in the dataset."""
    return sorted(df["game_name"].unique().tolist())


def get_number_pool(df: pd.DataFrame) -> list:
    """
    Infer the full pool of numbers used in the dataset
    (min number to max number, inclusive).
    """
    all_nums = [n for lst in df["numbers_list"] for n in lst]
    return list(range(min(all_nums), max(all_nums) + 1))


def load_from_records(records: pd.DataFrame) -> pd.DataFrame:
    """
    Validate a DataFrame that has game_name, draw_date, numbers columns
    (e.g. results fetched from PCSO) using the same rules as a CSV upload.
    Extra columns (jackpot, winners) are dropped.
    """
    return _validate_and_parse(records[["game_name", "draw_date", "numbers"]].copy())


def merge_draws(existing: Optional[pd.DataFrame], new: pd.DataFrame) -> pd.DataFrame:
    """Append `new` draws to `existing`, removing duplicates, sorted by date."""
    if existing is None or existing.empty:
        return new.sort_values("draw_date").reset_index(drop=True)
    combined = pd.concat([existing, new], ignore_index=True)
    combined = _deduplicate(combined)
    return combined.sort_values("draw_date").reset_index(drop=True)
