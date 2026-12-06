"""
simulation/backtester.py
------------------------
Rolling-window backtesting engine.

Methodology:
  For each test draw after the initial training window:
    1. Train all models on data up to (but not including) that draw.
    2. Generate N candidate combinations using the hybrid scorer.
    3. Score how many numbers in the best combination match the actual draw.
    4. Compare against a random baseline.

Metrics computed:
  - hit_count_per_draw      : list of partial match counts
  - roi_simulation          : cumulative "profit" under a fixed ticket cost
  - vs_random_distribution  : how model hit distribution compares to random

DISCLAIMER:
  Backtesting on lottery data is a retrospective exercise only.
  Performance on historical data is NOT indicative of future results.
  Lottery draws are statistically independent random events.
"""

import numpy as np
import pandas as pd
from typing import List, Optional, Callable, Dict
import time


class Backtester:
    """
    Rolling-window backtester for the hybrid scoring system.

    Usage
    -----
    bt = Backtester(
        df=df,
        pool=list(range(1, 43)),
        pick=6,
        min_train_size=50,
        step=1,
    )
    results = bt.run(
        train_fn=my_train_function,
        generate_fn=my_generate_function,
        n_candidates=10_000,
        top_n=5,
        ticket_cost=20.0,
        prize_table={3: 20, 4: 500, 5: 20000, 6: 1000000},
        progress_callback=my_callback,
    )
    """

    def __init__(
        self,
        df: pd.DataFrame,
        pool: List[int],
        pick: int = 6,
        min_train_size: int = 50,
        step: int = 1,
    ):
        """
        Parameters
        ----------
        df : pd.DataFrame    – full chronologically sorted draw history
        pool : list[int]     – valid number pool
        pick : int           – numbers per draw
        min_train_size : int – minimum draws before first test
        step : int           – evaluate every N-th draw (1 = every draw)
        """
        self.df = df.copy().reset_index(drop=True)
        self.pool = pool
        self.pick = pick
        self.min_train_size = min_train_size
        self.step = step

    def run(
        self,
        train_fn: Callable,
        generate_fn: Callable,
        n_candidates: int = 10_000,
        top_n: int = 5,
        ticket_cost: float = 20.0,
        prize_table: Optional[Dict[int, float]] = None,
        progress_callback: Optional[Callable] = None,
    ) -> dict:
        """
        Execute the rolling-window backtest.

        Parameters
        ----------
        train_fn : callable(train_df, pool) → dict of fitted models
          Must return a dict with at least these keys:
            "lstm_probs", "markov_probs", "poisson_probs", "cluster_scorer", "feat_fn"
        generate_fn : callable(models, pool, pick, n_candidates, top_n) → pd.DataFrame
          Returns a DataFrame with "combination" column (tuples).
        n_candidates : int
            Candidates per test window.
        top_n : int
            Top combinations evaluated per test window.
        ticket_cost : float
            Cost per ticket in currency units (for ROI simulation).
        prize_table : dict {match_count: prize_value}, optional
            Default: {3: 20, 4: 200, 5: 50000, 6: 6000000}
        progress_callback : callable(current_step, total_steps), optional

        Returns
        -------
        dict with keys:
            "draw_results"       : pd.DataFrame – per-draw metrics
            "summary"            : dict – aggregate stats
            "random_baseline"    : dict – random picker stats for comparison
        """
        if prize_table is None:
            prize_table = {3: 20, 4: 200, 5: 50_000, 6: 6_000_000}

        test_indices = list(
            range(self.min_train_size, len(self.df), self.step)
        )
        total_steps = len(test_indices)

        draw_results = []
        random_hits = []
        cumulative_roi = 0.0
        cumulative_random_roi = 0.0

        for step_idx, test_i in enumerate(test_indices):
            train_df = self.df.iloc[:test_i].copy()
            actual_draw = self.df.iloc[test_i]["numbers_list"]
            actual_set = set(actual_draw)
            draw_date = self.df.iloc[test_i]["draw_date"]

            # ── Train models on data up to this draw ─────────────────────────
            try:
                models = train_fn(train_df, self.pool)
            except Exception as e:
                if progress_callback:
                    progress_callback(step_idx + 1, total_steps)
                continue

            # ── Generate candidate combinations ───────────────────────────────
            try:
                candidates = generate_fn(
                    models, self.pool, self.pick, n_candidates, top_n
                )
            except Exception:
                if progress_callback:
                    progress_callback(step_idx + 1, total_steps)
                continue

            if candidates.empty:
                if progress_callback:
                    progress_callback(step_idx + 1, total_steps)
                continue

            # ── Evaluate best combination (top-1) ────────────────────────────
            best_combo = candidates.iloc[0]["combination"]
            best_hits = len(set(best_combo) & actual_set)
            best_prize = prize_table.get(best_hits, 0.0)

            # Evaluate all top-N for average
            all_hits = [
                len(set(row["combination"]) & actual_set)
                for _, row in candidates.iterrows()
            ]
            avg_hits = np.mean(all_hits)

            # ── ROI simulation ────────────────────────────────────────────────
            tickets_bought = top_n
            total_spent = tickets_bought * ticket_cost
            total_won = sum(prize_table.get(h, 0.0) for h in all_hits)
            net = total_won - total_spent
            cumulative_roi += net

            # ── Random baseline ───────────────────────────────────────────────
            import random
            random_combos = [
                tuple(sorted(random.sample(self.pool, self.pick)))
                for _ in range(top_n)
            ]
            rand_hits_list = [len(set(rc) & actual_set) for rc in random_combos]
            rand_avg_hits = np.mean(rand_hits_list)
            rand_prizes = sum(prize_table.get(h, 0.0) for h in rand_hits_list)
            cumulative_random_roi += rand_prizes - total_spent
            random_hits.extend(rand_hits_list)

            draw_results.append(
                {
                    "draw_date": draw_date,
                    "train_size": test_i,
                    "actual_draw": actual_draw,
                    "best_combo": best_combo,
                    "best_hits": best_hits,
                    "best_prize": best_prize,
                    "avg_hits_top_n": round(avg_hits, 3),
                    "net_roi_this_draw": round(net, 2),
                    "cumulative_roi": round(cumulative_roi, 2),
                    "random_avg_hits": round(rand_avg_hits, 3),
                    "cumulative_random_roi": round(cumulative_random_roi, 2),
                }
            )

            if progress_callback:
                progress_callback(step_idx + 1, total_steps)

        # ── Summary stats ─────────────────────────────────────────────────────
        results_df = pd.DataFrame(draw_results)
        model_hits_all = []
        for _, row in results_df.iterrows():
            model_hits_all.append(row["best_hits"])

        hit_dist_model = pd.Series(model_hits_all).value_counts().sort_index()
        hit_dist_random = pd.Series(random_hits).value_counts().sort_index()

        summary = {
            "total_draws_tested": len(results_df),
            "model_avg_hits": round(np.mean(model_hits_all), 3) if model_hits_all else 0,
            "random_avg_hits": round(np.mean(random_hits), 3) if random_hits else 0,
            "final_cumulative_roi": round(cumulative_roi, 2),
            "final_random_roi": round(cumulative_random_roi, 2),
            "model_hit_distribution": hit_dist_model.to_dict(),
            "random_hit_distribution": hit_dist_random.to_dict(),
        }

        return {
            "draw_results": results_df,
            "summary": summary,
            "random_baseline": {
                "avg_hits": summary["random_avg_hits"],
                "cumulative_roi": round(cumulative_random_roi, 2),
                "hit_distribution": hit_dist_random.to_dict(),
            },
        }


def quick_hit_rate(
    predicted_combo: list, actual_draw: list
) -> Dict[str, int]:
    """
    Utility: count full and partial matches between prediction and actual draw.

    Parameters
    ----------
    predicted_combo : list[int]
    actual_draw : list[int]

    Returns
    -------
    dict with keys: "matches", "total_predicted", "total_actual"
    """
    matches = len(set(predicted_combo) & set(actual_draw))
    return {
        "matches": matches,
        "total_predicted": len(predicted_combo),
        "total_actual": len(actual_draw),
    }
