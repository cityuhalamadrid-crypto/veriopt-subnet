"""
VeriOpt Incentive Mechanism v2 (Codex-Hardened):
  1. Context-Bound Commit-Reveal (binds epoch, task_id, miner_hotkey, solution, salt)
     with strict commit & reveal deadlines.
  2. Hamming-Distance Near-Duplicate Clustering (crushes both exact Sybil clones AND
     1-bit / 2-bit perturbation Sybil evasion by capping aggregate cluster reward).
  3. Zero-Anchored Exponential Scoring (`expm1(nv / T)`) eliminating softmax leakage.
  4. Safe Zero-Score Inactivity Policy: if an epoch has zero valid positive-improvement
     submissions, EMA decays toward zero and normalized weights return all-zero (burn)
     rather than letting an inactive sole miner retain 100% weight.
"""

from __future__ import annotations

from typing import Dict, List

import numpy as np

from .problem_gen import verify_solution
from .protocol import (
    CommitResponse,
    OptimizationTask,
    RevealResponse,
    VerificationResult,
    compute_commitment,
)


def _hamming_distance(a: List[int], b: List[int]) -> int:
    return sum(1 for x, y in zip(a, b) if x != y)


def _cluster_solutions(
    valid_uids: List[int],
    solutions: Dict[int, List[int]],
    max_hamming: int,
) -> Dict[int, List[int]]:
    """Connected-component clustering of solutions within Hamming distance <= max_hamming."""
    parent = {u: u for u in valid_uids}

    def find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(x: int, y: int) -> None:
        rx, ry = find(x), find(y)
        if rx != ry:
            parent[ry] = rx

    for i, u in enumerate(valid_uids):
        for v in valid_uids[i + 1:]:
            if _hamming_distance(solutions[u], solutions[v]) <= max_hamming:
                union(u, v)

    clusters: Dict[int, List[int]] = {}
    for u in valid_uids:
        root = find(u)
        clusters.setdefault(root, []).append(u)
    return clusters


class IncentiveEngine:
    def __init__(
        self,
        n_miners: int,
        ema_alpha: float = 0.25,
        temperature: float = 0.18,
        hamming_radius_frac: float = 0.08,
        min_active_ema: float = 0.02,
    ):
        self.n_miners = n_miners
        self.ema_alpha = ema_alpha
        self.temperature = temperature
        self.hamming_radius_frac = hamming_radius_frac
        self.min_active_ema = min_active_ema
        self.ema_scores = np.zeros(n_miners, dtype=np.float64)

    def score_epoch(
        self,
        task: OptimizationTask,
        commits: Dict[int, CommitResponse],
        reveals: Dict[int, RevealResponse],
        use_hamming_clustering: bool = True,
    ) -> tuple[List[VerificationResult], np.ndarray]:
        results: List[VerificationResult] = []
        valid_meta = {}
        valid_solutions: Dict[int, List[int]] = {}

        # Pass 1: Context-bound cryptographic Commit-Reveal + deadline + feasibility
        for uid in range(self.n_miners):
            c = commits.get(uid)
            r = reveals.get(uid)
            if c is None or r is None:
                results.append(VerificationResult(uid, False, False, 0.0, 0.0, -1, 0, 0.0, 0.0, "MISSING_RESPONSE"))
                continue
            if c.task_id != task.task_id or r.task_id != task.task_id or c.miner_hotkey != r.miner_hotkey:
                results.append(VerificationResult(uid, False, False, 0.0, 0.0, -1, 0, 0.0, 0.0, "CONTEXT_MISMATCH"))
                continue
            if c.arrival_sec > task.commit_deadline_sec:
                results.append(VerificationResult(uid, False, False, 0.0, 0.0, -1, 0, 0.0, 0.0, "COMMIT_TIMEOUT"))
                continue
            if r.reveal_latency_sec > task.reveal_deadline_sec:
                results.append(VerificationResult(uid, False, False, 0.0, 0.0, -1, 0, 0.0, 0.0, "REVEAL_TIMEOUT"))
                continue
            expected_hash = compute_commitment(task.epoch, task.task_id, c.miner_hotkey, r.solution, r.salt)
            if not c.commitment_hash or expected_hash != c.commitment_hash:
                results.append(VerificationResult(uid, False, False, 0.0, 0.0, -1, 0, 0.0, 0.0, "COMMIT_MISMATCH"))
                continue
            feasible, obj, reason = verify_solution(task, r.solution)
            if not feasible:
                results.append(VerificationResult(uid, False, True, 0.0, 0.0, -1, 0, 0.0, 0.0, reason))
                continue
            valid_meta[uid] = (obj, c.arrival_sec)
            valid_solutions[uid] = r.solution

        # Pass 2: Hamming-distance clustering (max_hamming=0 mimics naive exact-hash dedup)
        max_hamming = max(2, int(round(self.hamming_radius_frac * task.n_vars))) if use_hamming_clustering else 0
        valid_uids = sorted(valid_meta.keys())
        clusters = _cluster_solutions(valid_uids, valid_solutions, max_hamming)

        # Assign cluster leaders (highest verified objective, tie-broken by earliest arrival_sec)
        # and cap aggregate cluster budget so cloning or 1-bit perturbing NEVER increases share!
        cluster_best_eff: Dict[int, float] = {}
        uid_cluster_info = {}
        for cid_idx, (_, members) in enumerate(sorted(clusters.items())):
            k = len(members)
            # Sort members by (-verified_obj, arrival_sec, uid)
            members_sorted = sorted(members, key=lambda u: (-valid_meta[u][0], valid_meta[u][1], u))
            leader = members_sorted[0]
            leader_obj, leader_arr = valid_meta[leader]
            leader_impr = max(0.0, leader_obj - task.baseline_obj)
            # Aggregate cluster budget = single-leader improvement (zero gain from spawning clones!)
            cluster_best_eff[cid_idx] = leader_impr

            for rank_in_cluster, u in enumerate(members_sorted):
                obj, arr = valid_meta[u]
                impr = max(0.0, obj - task.baseline_obj)
                if k == 1:
                    mult = 1.0
                    reason = "OK"
                elif rank_in_cluster == 0:
                    # Leader retains 100% of single-cluster budget if earliest, else penalized if late
                    mult = 1.0 if arr <= min(valid_meta[m][1] for m in members) + 1e-6 else 0.5
                    reason = f"CLUSTER_LEADER (k={k}, d_H<={max_hamming})"
                else:
                    # Near-duplicate Sybil clones / 1-bit flippers receive zero emission!
                    mult = 0.0
                    reason = f"SYBIL_NEAR_DUP_CRUSHED (k={k}, d_H<={max_hamming})"
                uid_cluster_info[u] = (cid_idx, k, obj, impr, mult, reason)

        # Pass 3: Zero-anchored exponential scoring (`expm1`) over cluster-capped effective scores
        eff_scores = {u: info[3] * info[4] for u, info in uid_cluster_info.items()}
        max_eff = max(eff_scores.values(), default=0.0)
        epoch_scores = np.zeros(self.n_miners, dtype=np.float64)

        if max_eff > 1e-9:
            # Zero-anchored: nv=0 -> expm1(0)=0 (zero softmax leakage!)
            raw_weights = {u: float(np.expm1((eff_scores[u] / max_eff) / self.temperature)) for u in valid_uids}
            z_sum = sum(raw_weights.values())
            for u in valid_uids:
                cid_idx, k, obj, impr, mult, reason = uid_cluster_info[u]
                sc = raw_weights[u] / z_sum if z_sum > 1e-12 else 0.0
                epoch_scores[u] = sc
                results.append(VerificationResult(u, True, True, obj, round(impr, 4), cid_idx, k, mult, round(sc, 6), reason))
        else:
            for u in valid_uids:
                cid_idx, k, obj, impr, mult, reason = uid_cluster_info[u]
                results.append(VerificationResult(u, True, True, obj, round(impr, 4), cid_idx, k, mult, 0.0, reason))

        # Pass 4: EMA update + Safe Zero-Score Inactivity Policy
        self.ema_scores = (1.0 - self.ema_alpha) * self.ema_scores + self.ema_alpha * epoch_scores
        if max_eff <= 1e-9:
            # Explicit zero-score epoch burn policy: never reward inactive miners when nobody solved!
            weights = np.zeros(self.n_miners, dtype=np.float64)
        else:
            active = np.where(self.ema_scores >= self.min_active_ema, self.ema_scores, 0.0)
            w_sum = float(np.sum(active))
            weights = active / w_sum if w_sum > 1e-12 else np.zeros(self.n_miners, dtype=np.float64)

        results.sort(key=lambda r: r.miner_uid)
        return results, weights
