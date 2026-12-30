"""
Procedural NP-Hard Problem Generator & O(n^2) Exact Deterministic Verifier.
Derives every epoch's challenge from unpredictable runtime/chain entropy
(e.g., Bittensor block hash + validator ephemeral nonce), preventing precomputation.
"""

from __future__ import annotations

import hashlib
import secrets
from typing import List, Optional, Tuple

import numpy as np

from .protocol import OptimizationTask


def generate_epoch_task(
    epoch: int,
    block_entropy: Optional[str] = None,
    n_vars: int = 48,
) -> OptimizationTask:
    """Generate a fresh, unpredictable NP-hard Quadratic Knapsack instance."""
    entropy = block_entropy if block_entropy is not None else secrets.token_hex(16)
    h = hashlib.sha256(f"{entropy}:{epoch}".encode("utf-8")).hexdigest()
    seed = int(h[:8], 16)
    rng = np.random.default_rng(seed)

    weights = np.round(rng.uniform(4.0, 22.0, size=n_vars), 2)
    capacity = round(float(np.sum(weights) * rng.uniform(0.35, 0.45)), 2)
    linear = np.round(rng.uniform(5.0, 30.0, size=n_vars), 2)

    raw_q = rng.normal(0.0, 4.5, size=(n_vars, n_vars))
    mask = rng.random((n_vars, n_vars)) < 0.25
    q = np.triu(raw_q * mask, k=1)
    q = np.round(q + q.T, 2)

    baseline_sol = greedy_baseline(weights, capacity, linear)
    baseline_obj = evaluate_objective(baseline_sol, linear, q)

    return OptimizationTask(
        epoch=epoch,
        task_id=f"epoch-{epoch}-{h[:10]}",
        problem_type="capacitated_quadratic_knapsack",
        n_vars=n_vars,
        weights=weights.tolist(),
        capacity=capacity,
        linear_rewards=linear.tolist(),
        quadratic_synergy=q.tolist(),
        baseline_obj=round(baseline_obj, 4),
    )


def greedy_baseline(weights: np.ndarray, capacity: float, linear: np.ndarray) -> List[int]:
    order = np.argsort(-(linear / np.maximum(weights, 1e-6)))
    sol = [0] * len(weights)
    used = 0.0
    for idx in order:
        if used + weights[idx] <= capacity:
            sol[int(idx)] = 1
            used += float(weights[idx])
    return sol


def evaluate_objective(solution: List[int], linear: np.ndarray, q: np.ndarray) -> float:
    x = np.asarray(solution, dtype=np.float64)
    return float(np.dot(linear, x) + 0.5 * float(x @ q @ x))


def verify_solution(task: OptimizationTask, solution: List[int]) -> Tuple[bool, float, str]:
    """O(n^2) deterministic, zero-oracle feasibility and objective verifier."""
    if not isinstance(solution, list) or len(solution) != task.n_vars:
        return False, 0.0, "INVALID_LENGTH"
    if any(v not in (0, 1) for v in solution):
        return False, 0.0, "NON_BINARY"
    w = np.asarray(task.weights, dtype=np.float64)
    x = np.asarray(solution, dtype=np.float64)
    used_cap = float(np.dot(w, x))
    if used_cap > task.capacity + 1e-6:
        return False, 0.0, f"CAPACITY_EXCEEDED ({used_cap:.2f} > {task.capacity:.2f})"
    obj = evaluate_objective(solution, np.asarray(task.linear_rewards), np.asarray(task.quadratic_synergy))
    return True, round(obj, 4), "OK"
