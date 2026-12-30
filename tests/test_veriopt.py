#!/usr/bin/env python3
"""Unit & Adversarial Mechanism Verification Suite for VeriOpt Subnet v2."""

from __future__ import annotations

import unittest
import numpy as np

from veriopt.incentive import IncentiveEngine
from veriopt.miner import make_salt, solve_simulated_annealing
from veriopt.problem_gen import evaluate_objective, generate_epoch_task, greedy_baseline, verify_solution
from veriopt.protocol import CommitResponse, RevealResponse, compute_commitment
from adversarial_benchmark import make_1bit_perturbations


class TestVeriOptSubnetV2(unittest.TestCase):
    def test_deterministic_verifier_rejects_infeasible(self):
        task = generate_epoch_task(epoch=7, block_entropy="unit-7", n_vars=32)
        ok, _, reason = verify_solution(task, [1] * 32)
        self.assertFalse(ok)
        self.assertIn("CAPACITY_EXCEEDED", reason)

    def test_context_bound_commit_rejects_replay_and_timeout(self):
        task = generate_epoch_task(epoch=8, block_entropy="unit-8", n_vars=32)
        sol = solve_simulated_annealing(task, steps=400, seed=1)
        salt = make_salt()
        wrong_hk_hash = compute_commitment(task.epoch, task.task_id, "hotkey-other", sol, salt)
        engine = IncentiveEngine(n_miners=2)
        res, w = engine.score_epoch(
            task,
            {
                0: CommitResponse(0, "hotkey-0", task.task_id, wrong_hk_hash, 1.0),
                1: CommitResponse(1, "hotkey-1", task.task_id, compute_commitment(task.epoch, task.task_id, "hotkey-1", sol, salt), 1.0),
            },
            {
                0: RevealResponse(0, "hotkey-0", task.task_id, sol, salt, 999.0, 0.5),
                1: RevealResponse(1, "hotkey-1", task.task_id, sol, salt, 999.0, 99.0),  # reveal timeout!
            },
        )
        self.assertEqual(res[0].reason, "COMMIT_MISMATCH")
        self.assertEqual(res[1].reason, "REVEAL_TIMEOUT")
        self.assertEqual(float(np.sum(w)), 0.0)

    def test_one_bit_perturbation_sybil_crushed_to_zero(self):
        task = generate_epoch_task(epoch=9, block_entropy="unit-9", n_vars=48)
        lin, q = np.asarray(task.linear_rewards), np.asarray(task.quadratic_synergy)
        sol_honest = solve_simulated_annealing(task, steps=1500, seed=42)
        flips = make_1bit_perturbations(task, sol_honest, k=3)

        commits, reveals = {}, {}
        for uid, sol, arr in [
            (0, sol_honest, 1.2),
            (1, flips[0], 1.8),
            (2, flips[1], 1.9),
            (3, flips[2], 2.0),
        ]:
            hk = f"hotkey-{uid}"
            salt = make_salt()
            commits[uid] = CommitResponse(uid, hk, task.task_id, compute_commitment(task.epoch, task.task_id, hk, sol, salt), arr)
            reveals[uid] = RevealResponse(uid, hk, task.task_id, sol, salt, evaluate_objective(sol, lin, q), 0.3)

        engine = IncentiveEngine(n_miners=4)
        _, w = engine.score_epoch(task, commits, reveals, use_hamming_clustering=True)
        self.assertEqual(round(float(w[0]), 4), 1.0)
        self.assertEqual(float(np.sum(w[1:])), 0.0)

    def test_zero_score_inactivity_burn_prevents_stale_100pct(self):
        task1 = generate_epoch_task(epoch=10, block_entropy="unit-10", n_vars=32)
        sol = solve_simulated_annealing(task1, steps=400, seed=2)
        salt = make_salt()
        engine = IncentiveEngine(n_miners=1)
        _, w1 = engine.score_epoch(
            task1,
            {0: CommitResponse(0, "hotkey-0", task1.task_id, compute_commitment(task1.epoch, task1.task_id, "hotkey-0", sol, salt), 0.5)},
            {0: RevealResponse(0, "hotkey-0", task1.task_id, sol, salt, 100.0, 0.2)},
        )
        self.assertGreater(w1[0], 0.9)
        # Next epoch: miner submits empty hash -> weights must burn to 0.0 (not stay 1.0!)
        task2 = generate_epoch_task(epoch=11, block_entropy="unit-11", n_vars=32)
        _, w2 = engine.score_epoch(
            task2,
            {0: CommitResponse(0, "hotkey-0", task2.task_id, "", 0.5)},
            {0: RevealResponse(0, "hotkey-0", task2.task_id, sol, salt, 100.0, 0.2)},
        )
        self.assertEqual(float(w2[0]), 0.0)

    def test_lazy_baseline_gets_zero(self):
        task = generate_epoch_task(epoch=12, block_entropy="unit-12", n_vars=32)
        base = greedy_baseline(np.asarray(task.weights), task.capacity, np.asarray(task.linear_rewards))
        salt = make_salt()
        engine = IncentiveEngine(n_miners=1)
        res, w = engine.score_epoch(
            task,
            {0: CommitResponse(0, "hotkey-0", task.task_id, compute_commitment(task.epoch, task.task_id, "hotkey-0", base, salt), 0.1)},
            {0: RevealResponse(0, "hotkey-0", task.task_id, base, salt, task.baseline_obj, 0.1)},
        )
        self.assertEqual(res[0].improvement_over_baseline, 0.0)
        self.assertEqual(float(w[0]), 0.0)


if __name__ == "__main__":
    unittest.main()
