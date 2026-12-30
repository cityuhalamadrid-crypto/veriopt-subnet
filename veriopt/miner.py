"""
VeriOpt Miner Archetypes:
  1. Honest Simulated-Annealing + 2-Opt Local Search Miner (high-quality solver)
  2. Honest Tabu / Multi-Start Greedy+Swap Miner (medium-high solver)
  3. Lazy Baseline Miner (copies greedy baseline)
  4. Adversarial Front-Runner / Solution Thief (copies best committed solution late)
  5. Adversarial Sybil Cartel (3 UIDs submitting identical cloned solutions)
  6. Adversarial Hallucinator / Capacity-Violating Spammer
"""

from __future__ import annotations

import secrets
from typing import List, Tuple

import numpy as np

from .problem_gen import evaluate_objective, greedy_baseline
from .protocol import OptimizationTask


def solve_simulated_annealing(task: OptimizationTask, steps: int = 1800, seed: int = 42) -> List[int]:
    rng = np.random.default_rng(seed + task.epoch)
    w = np.asarray(task.weights, dtype=np.float64)
    lin = np.asarray(task.linear_rewards, dtype=np.float64)
    q = np.asarray(task.quadratic_synergy, dtype=np.float64)

    curr = greedy_baseline(w, task.capacity, lin)
    curr_w = float(np.dot(w, curr))
    curr_obj = evaluate_objective(curr, lin, q)
    best = list(curr)
    best_obj = curr_obj

    t0, t1 = 18.0, 0.05
    for step in range(steps):
        temp = t0 * ((t1 / t0) ** (step / max(1, steps - 1)))
        cand = list(curr)
        # 50% single bit-flip, 50% 1-in / 1-out swap
        if rng.random() < 0.5:
            i = int(rng.integers(0, task.n_vars))
            cand[i] = 1 - cand[i]
            new_w = curr_w + (w[i] if cand[i] == 1 else -w[i])
        else:
            ones = [idx for idx, v in enumerate(curr) if v == 1]
            zeros = [idx for idx, v in enumerate(curr) if v == 0]
            if not ones or not zeros:
                continue
            i = int(rng.choice(ones))
            j = int(rng.choice(zeros))
            cand[i], cand[j] = 0, 1
            new_w = curr_w - w[i] + w[j]

        if new_w > task.capacity + 1e-9:
            continue
        cand_obj = evaluate_objective(cand, lin, q)
        delta = cand_obj - curr_obj
        if delta >= 0 or rng.random() < np.exp(delta / max(temp, 1e-6)):
            curr, curr_w, curr_obj = cand, new_w, cand_obj
            if curr_obj > best_obj:
                best, best_obj = list(curr), curr_obj
    return best


def solve_local_swap(task: OptimizationTask, restarts: int = 8, seed: int = 101) -> List[int]:
    rng = np.random.default_rng(seed + task.epoch)
    w = np.asarray(task.weights, dtype=np.float64)
    lin = np.asarray(task.linear_rewards, dtype=np.float64)
    q = np.asarray(task.quadratic_synergy, dtype=np.float64)

    best = greedy_baseline(w, task.capacity, lin)
    best_obj = evaluate_objective(best, lin, q)

    for _ in range(restarts):
        order = rng.permutation(task.n_vars)
        curr = [0] * task.n_vars
        used = 0.0
        for idx in order:
            if used + w[idx] <= task.capacity:
                curr[int(idx)] = 1
                used += float(w[idx])
        curr_obj = evaluate_objective(curr, lin, q)
        improved = True
        while improved:
            improved = False
            for i in range(task.n_vars):
                cand = list(curr)
                cand[i] = 1 - cand[i]
                new_w = used + (w[i] if cand[i] == 1 else -w[i])
                if new_w <= task.capacity + 1e-9:
                    c_obj = evaluate_objective(cand, lin, q)
                    if c_obj > curr_obj + 1e-6:
                        curr, used, curr_obj = cand, new_w, c_obj
                        improved = True
        if curr_obj > best_obj:
            best, best_obj = list(curr), curr_obj
    return best


def make_salt() -> str:
    return secrets.token_hex(12)
