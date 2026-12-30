"""
Bittensor Synapse & Subtensor Adapter for VeriOpt Subnet.
Automatically uses the real `bittensor` SDK when installed (e.g., on Testnet
or Mainnet), and falls back cleanly to local dataclasses for zero-dependency
CI, unit tests, and adversarial mechanism benchmarks.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

try:
    import bittensor as bt
    HAS_BITTENSOR = True
except ImportError:
    bt = None
    HAS_BITTENSOR = False


if HAS_BITTENSOR:
    class VeriOptCommitSynapse(bt.Synapse):
        epoch: int = 0
        task_id: str = ""
        n_vars: int = 0
        weights: List[float] = []
        capacity: float = 0.0
        linear_rewards: List[float] = []
        quadratic_synergy: List[List[float]] = []
        commitment_hash: Optional[str] = None

        def deserialize(self) -> Optional[str]:
            return self.commitment_hash

    class VeriOptRevealSynapse(bt.Synapse):
        epoch: int = 0
        task_id: str = ""
        solution: Optional[List[int]] = None
        salt: Optional[str] = None
        claimed_obj: Optional[float] = None

        def deserialize(self) -> Dict[str, Any]:
            return {
                "solution": self.solution,
                "salt": self.salt,
                "claimed_obj": self.claimed_obj,
            }
else:
    @dataclass
    class VeriOptCommitSynapse:
        epoch: int = 0
        task_id: str = ""
        n_vars: int = 0
        weights: List[float] = field(default_factory=list)
        capacity: float = 0.0
        linear_rewards: List[float] = field(default_factory=list)
        quadratic_synergy: List[List[float]] = field(default_factory=list)
        commitment_hash: Optional[str] = None

        def deserialize(self) -> Optional[str]:
            return self.commitment_hash

    @dataclass
    class VeriOptRevealSynapse:
        epoch: int = 0
        task_id: str = ""
        solution: Optional[List[int]] = None
        salt: Optional[str] = None
        claimed_obj: Optional[float] = None

        def deserialize(self) -> Dict[str, Any]:
            return {
                "solution": self.solution,
                "salt": self.salt,
                "claimed_obj": self.claimed_obj,
            }
