"""
VeriOpt Subnet — Protocol & Context-Bound Cryptographic Commit-Reveal Definitions.
Commitments bind (epoch, task_id, miner_hotkey, solution, salt) via SHA-256
to prevent cross-epoch, cross-task, and cross-UID commitment replay.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import List


def compute_commitment(
    epoch: int,
    task_id: str,
    miner_hotkey: str,
    solution: List[int],
    salt: str,
) -> str:
    payload = json.dumps(
        {
            "epoch": epoch,
            "task_id": task_id,
            "miner_hotkey": miner_hotkey,
            "solution": solution,
            "salt": salt,
        },
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


@dataclass
class OptimizationTask:
    """Fresh procedurally generated NP-hard QUBO / Capacitated Allocation instance."""
    epoch: int
    task_id: str
    problem_type: str
    n_vars: int
    weights: List[float]
    capacity: float
    linear_rewards: List[float]
    quadratic_synergy: List[List[float]]
    baseline_obj: float
    commit_deadline_sec: float = 12.0
    reveal_deadline_sec: float = 6.0


@dataclass
class CommitResponse:
    miner_uid: int
    miner_hotkey: str
    task_id: str
    commitment_hash: str
    arrival_sec: float


@dataclass
class RevealResponse:
    miner_uid: int
    miner_hotkey: str
    task_id: str
    solution: List[int]
    salt: str
    claimed_obj: float
    reveal_latency_sec: float


@dataclass
class VerificationResult:
    miner_uid: int
    feasible: bool
    commitment_valid: bool
    verified_obj: float
    improvement_over_baseline: float
    cluster_id: int
    cluster_size: int
    sybil_multiplier: float
    raw_score: float
    reason: str = "OK"
