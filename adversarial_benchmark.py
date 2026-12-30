#!/usr/bin/env python3
"""
VeriOpt Subnet v2 — Competitive Adversarial Stress-Test (Before vs. After Hamming Defense).
Tests 8 miners across 25 fresh epochs including COMPETITIVE adversaries:
  UID 0: Honest Simulated-Annealing Solver (high compute)
  UID 1: Honest Multi-Start Local-Swap Solver (medium compute)
  UID 2: Lazy Baseline Copier (returns greedy baseline)
  UID 3: Adversarial Solution Thief (copies UID 0 exact solution +1.5s late)
  UID 4, 5, 6: COMPETITIVE 3-UID 1-Bit-Flip Perturbation Sybil Cartel
               (copies UID 0's winning SA solution and flips 1 feasible bit each!)
  UID 7: Infeasible Capacity-Violating Spammer

Compares:
  - Naive Exact-Hash Dedup (`use_hamming_clustering=False`): 1-bit Sybils steal massive share!
  - VeriOpt v2 Hamming-Cluster Cap (`use_hamming_clustering=True`): 1-bit Sybils crushed to 0.0%!
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List

import numpy as np

from veriopt.incentive import IncentiveEngine
from veriopt.miner import make_salt, solve_local_swap, solve_simulated_annealing
from veriopt.problem_gen import evaluate_objective, generate_epoch_task, greedy_baseline
from veriopt.protocol import CommitResponse, OptimizationTask, RevealResponse, compute_commitment

OUT_DIR = Path(__file__).resolve().parent


def make_1bit_perturbations(task: OptimizationTask, base_sol: List[int], k: int = 3) -> List[List[int]]:
    """Generate the top-k highest-objective feasible 1-bit flip variants of base_sol."""
    w = np.asarray(task.weights, dtype=np.float64)
    lin = np.asarray(task.linear_rewards, dtype=np.float64)
    q = np.asarray(task.quadratic_synergy, dtype=np.float64)
    cands = []
    for i in range(task.n_vars):
        alt = list(base_sol)
        alt[i] = 1 - alt[i]
        if float(np.dot(w, alt)) <= task.capacity + 1e-9:
            cands.append((evaluate_objective(alt, lin, q), alt))
    cands.sort(key=lambda x: x[0], reverse=True)
    return [c[1] for c in cands[:k]]


def run_suite(use_hamming: bool, n_epochs: int = 25) -> dict:
    n_miners = 8
    roles = {
        0: "Honest SA Solver",
        1: "Honest Local-Swap Solver",
        2: "Lazy Baseline Copier",
        3: "Exact Solution Thief",
        4: "1-Bit Flip Sybil #1",
        5: "1-Bit Flip Sybil #2",
        6: "1-Bit Flip Sybil #3",
        7: "Infeasible Spammer",
    }
    engine = IncentiveEngine(n_miners=n_miners, ema_alpha=0.25, temperature=0.18)
    w_hist, impr_hist = [], []

    for ep in range(1, n_epochs + 1):
        task = generate_epoch_task(epoch=ep, block_entropy=f"bench-seed-{ep}", n_vars=48)
        lin, q, w = np.asarray(task.linear_rewards), np.asarray(task.quadratic_synergy), np.asarray(task.weights)

        sol_sa = solve_simulated_annealing(task, steps=1800, seed=42)
        sol_ls = solve_local_swap(task, restarts=8, seed=101)
        sol_base = greedy_baseline(w, task.capacity, lin)
        sybil_flips = make_1bit_perturbations(task, sol_sa, k=3)
        sol_spam = [1] * task.n_vars

        raw_plans = [
            (0, sol_sa, 1.8),
            (1, sol_ls, 1.4),
            (2, sol_base, 0.2),
            (3, sol_sa, 3.3),
            (4, sybil_flips[0], 2.1),
            (5, sybil_flips[1], 2.2),
            (6, sybil_flips[2], 2.3),
            (7, sol_spam, 0.3),
        ]
        commits, reveals = {}, {}
        for uid, sol, arr in raw_plans:
            hk = f"hotkey-{uid}"
            salt = make_salt()
            c_hash = compute_commitment(task.epoch, task.task_id, hk, sol, salt)
            commits[uid] = CommitResponse(uid, hk, task.task_id, c_hash, arr)
            reveals[uid] = RevealResponse(uid, hk, task.task_id, sol, salt, evaluate_objective(sol, lin, q), 0.4)

        results, weights = engine.score_epoch(task, commits, reveals, use_hamming_clustering=use_hamming)
        w_hist.append(weights.copy())
        best_honest = max(results[0].verified_obj, results[1].verified_obj)
        impr_hist.append((best_honest - task.baseline_obj) / max(1e-6, task.baseline_obj) * 100.0)

    final_w = [round(float(x), 4) for x in w_hist[-1]]
    return {
        "use_hamming_clustering": use_hamming,
        "avg_honest_improvement_pct": round(float(np.mean(impr_hist)), 2),
        "honest_share_pct": round((final_w[0] + final_w[1]) * 100.0, 2),
        "sybil_1bit_cartel_share_pct": round(sum(final_w[4:7]) * 100.0, 2),
        "all_adversarial_share_pct": round(sum(final_w[2:]) * 100.0, 2),
        "final_simulated_weights": {f"UID_{i} ({roles[i]})": final_w[i] for i in range(n_miners)},
        "weight_history": [[round(float(v), 4) for v in row] for row in w_hist],
        "impr_history": [round(float(v), 2) for v in impr_hist],
    }


def main():
    before = run_suite(use_hamming=False, n_epochs=25)
    after = run_suite(use_hamming=True, n_epochs=25)
    summary = {
        "subnet": "VeriOpt v2 — Proof of Feasibility & Objective Value Subnet",
        "n_epochs": 25,
        "before_exact_hash_only": {k: v for k, v in before.items() if not k.endswith("_history")},
        "after_hamming_cluster_cap": {k: v for k, v in after.items() if not k.endswith("_history")},
    }
    (OUT_DIR / "benchmark_results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
