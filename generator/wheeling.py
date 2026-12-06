"""
generator/wheeling.py
---------------------
Coverage optimizer using lottery wheeling systems.

A "wheel" is a mathematically designed set of tickets that GUARANTEES
you'll match a minimum number of balls IF a certain number of your
chosen numbers are in the draw.

This is NOT prediction — it's coverage efficiency. You pick N numbers
you want to play, and the wheel generates the minimum set of tickets
that covers all combinations within a guarantee threshold.

Types implemented:
  - Full Wheel: every possible combination of your picked numbers
  - Abbreviated Wheel: reduced tickets with partial guarantee
  - Key Number Wheel: one "key" number appears in every ticket
"""

import pandas as pd
import numpy as np
from itertools import combinations
from typing import List, Optional, Tuple


def full_wheel(numbers: List[int], pick: int = 6) -> List[Tuple]:
    """
    Generate ALL combinations of `numbers` taken `pick` at a time.

    Guarantee: If ALL of your chosen numbers contain the winning numbers,
    you are guaranteed to have a ticket with all `pick` matches.

    Parameters
    ----------
    numbers : list[int]   – your chosen numbers (e.g. 8–15 numbers)
    pick : int            – numbers per ticket (6 for 6/49)

    Returns
    -------
    list of tuples – each tuple is one ticket
    """
    if len(numbers) < pick:
        raise ValueError(f"Need at least {pick} numbers, got {len(numbers)}.")
    if len(numbers) > 20:
        raise ValueError(
            "Full wheel with >20 numbers generates too many tickets. "
            "Use abbreviated wheel instead."
        )
    return [tuple(sorted(c)) for c in combinations(sorted(numbers), pick)]


def abbreviated_wheel(
    numbers: List[int],
    pick: int = 6,
    guarantee: int = 3,
    max_tickets: int = 20,
) -> List[Tuple]:
    """
    Generate a reduced set of tickets that attempts to cover combinations
    while staying under a ticket limit.

    This uses a greedy set-cover approach:
      1. Generate all C(n, pick) combinations of the chosen numbers.
      2. Greedily pick tickets that cover the most uncovered `guarantee`-subsets.
      3. Stop when all subsets are covered or max_tickets is reached.

    Parameters
    ----------
    numbers : list[int]   – your chosen numbers (recommend 7–15)
    pick : int            – numbers per ticket
    guarantee : int       – minimum match guarantee (3 or 4 recommended)
    max_tickets : int     – hard cap on number of tickets

    Returns
    -------
    list of tuples
    """
    numbers = sorted(numbers)
    if len(numbers) < pick:
        raise ValueError(f"Need at least {pick} numbers.")

    all_combos = list(combinations(numbers, pick))
    all_subsets = set(combinations(numbers, guarantee))
    covered = set()
    selected = []

    for _ in range(max_tickets):
        if covered >= all_subsets:
            break

        # Pick the combo that covers the most new subsets
        best_combo = None
        best_new = -1
        for combo in all_combos:
            new = set(combinations(combo, guarantee)) - covered
            if len(new) > best_new:
                best_new = len(new)
                best_combo = combo

        if best_combo is None or best_new == 0:
            break

        selected.append(best_combo)
        covered |= set(combinations(best_combo, guarantee))
        all_combos.remove(best_combo)

    coverage_pct = round(len(covered) / len(all_subsets) * 100, 1) if all_subsets else 0
    return selected, coverage_pct


def key_number_wheel(
    key_number: int,
    other_numbers: List[int],
    pick: int = 6,
) -> List[Tuple]:
    """
    Generate tickets where `key_number` appears in EVERY ticket.

    If your key number is drawn, you are guaranteed to have partial matches
    across all tickets.

    Parameters
    ----------
    key_number : int       – the number you're most confident about
    other_numbers : list   – remaining numbers to wheel around the key
    pick : int             – numbers per ticket

    Returns
    -------
    list of tuples
    """
    if key_number in other_numbers:
        other_numbers = [n for n in other_numbers if n != key_number]

    if len(other_numbers) < pick - 1:
        raise ValueError(
            f"Need at least {pick - 1} other numbers to form tickets."
        )

    tickets = []
    for combo in combinations(sorted(other_numbers), pick - 1):
        ticket = tuple(sorted([key_number] + list(combo)))
        tickets.append(ticket)

    return tickets


def tickets_to_dataframe(tickets: List[Tuple], pool_size: int = 49) -> pd.DataFrame:
    """
    Convert a list of ticket tuples into a display DataFrame.

    Parameters
    ----------
    tickets : list of tuples
    pool_size : int

    Returns
    -------
    pd.DataFrame with columns: ticket_no, numbers, formatted
    """
    rows = []
    for i, t in enumerate(tickets, 1):
        rows.append({
            "ticket_no": i,
            "numbers": list(t),
            "formatted": "  ".join(f"{n:02d}" for n in sorted(t)),
        })
    return pd.DataFrame(rows)


def check_ticket_hits(ticket: tuple, draw: List[int]) -> dict:
    """
    Check how many numbers in a ticket matched a draw.

    Parameters
    ----------
    ticket : tuple of ints
    draw : list of ints

    Returns
    -------
    dict with matched_numbers, hit_count, ticket
    """
    draw_set = set(draw)
    matched = [n for n in ticket if n in draw_set]
    return {
        "ticket": ticket,
        "matched_numbers": matched,
        "hit_count": len(matched),
    }
