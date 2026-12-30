#!/usr/bin/env python3
"""
VeriOpt Subnet v2 — Miner Neuron (Testnet & Local Mode).
Binds SHA-256 commitments to (epoch, task_id, miner_hotkey, solution, salt).
"""

from __future__ import annotations

import argparse
import time
from typing import Dict, Tuple

import numpy as np

from veriopt.miner import make_salt, solve_simulated_annealing
from veriopt.problem_gen import evaluate_objective
from veriopt.protocol import OptimizationTask, compute_commitment
from veriopt.synapse import HAS_BITTENSOR, VeriOptCommitSynapse, VeriOptRevealSynapse


class VeriOptMiner:
    def __init__(self, hotkey: str = "local-miner-hotkey", steps: int = 1800, seed: int = 42):
        self.hotkey = hotkey
        self.steps = steps
        self.seed = seed
        self._cache: Dict[str, Tuple[list[int], str, float]] = {}

    def handle_commit(self, synapse: VeriOptCommitSynapse) -> VeriOptCommitSynapse:
        task = OptimizationTask(
            epoch=synapse.epoch,
            task_id=synapse.task_id,
            problem_type="capacitated_quadratic_knapsack",
            n_vars=synapse.n_vars,
            weights=synapse.weights,
            capacity=synapse.capacity,
            linear_rewards=synapse.linear_rewards,
            quadratic_synergy=synapse.quadratic_synergy,
            baseline_obj=0.0,
        )
        sol = solve_simulated_annealing(task, steps=self.steps, seed=self.seed)
        salt = make_salt()
        obj = evaluate_objective(sol, np.asarray(task.linear_rewards), np.asarray(task.quadratic_synergy))
        self._cache[task.task_id] = (sol, salt, obj)
        synapse.commitment_hash = compute_commitment(task.epoch, task.task_id, self.hotkey, sol, salt)
        return synapse

    def handle_reveal(self, synapse: VeriOptRevealSynapse) -> VeriOptRevealSynapse:
        entry = self._cache.pop(synapse.task_id, None)
        if entry is not None:
            sol, salt, obj = entry
            synapse.solution = sol
            synapse.salt = salt
            synapse.claimed_obj = round(obj, 4)
        return synapse


def main():
    parser = argparse.ArgumentParser(description="VeriOpt v2 Bittensor Miner Neuron")
    parser.add_argument("--netuid", type=int, default=1)
    parser.add_argument("--subtensor.network", dest="network", default="test")
    parser.add_argument("--wallet.name", dest="wallet_name", default="miner")
    parser.add_argument("--wallet.hotkey", dest="hotkey", default="default")
    parser.add_argument("--steps", type=int, default=1800)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()

    if args.local_smoke or not HAS_BITTENSOR:
        from veriopt.problem_gen import generate_epoch_task, verify_solution
        miner = VeriOptMiner(hotkey="local-miner-0", steps=args.steps)
        task = generate_epoch_task(epoch=1)
        c_syn = VeriOptCommitSynapse(
            epoch=task.epoch, task_id=task.task_id, n_vars=task.n_vars,
            weights=task.weights, capacity=task.capacity,
            linear_rewards=task.linear_rewards, quadratic_synergy=task.quadratic_synergy,
        )
        t0 = time.perf_counter()
        c_syn = miner.handle_commit(c_syn)
        r_syn = miner.handle_reveal(VeriOptRevealSynapse(epoch=task.epoch, task_id=task.task_id))
        dt = time.perf_counter() - t0
        ok, obj, reason = verify_solution(task, r_syn.solution)
        print(f"[Local Smoke] task={task.task_id} | commit={c_syn.commitment_hash[:12]}... | "
              f"feasible={ok} ({reason}) | baseline={task.baseline_obj:.2f} -> miner={obj:.2f} "
              f"(+{(obj - task.baseline_obj)/task.baseline_obj*100:.1f}%) in {dt*1000:.1f} ms")
        return

    import bittensor as bt
    wallet = bt.wallet(name=args.wallet_name, hotkey=args.hotkey)
    subtensor = bt.subtensor(network=args.network)
    miner = VeriOptMiner(hotkey=wallet.hotkey.ss58_address, steps=args.steps)
    axon = bt.axon(wallet=wallet)
    axon.attach(forward_fn=miner.handle_commit).attach(forward_fn=miner.handle_reveal)
    axon.serve(netuid=args.netuid, subtensor=subtensor).start()
    print(f"VeriOpt v2 Miner live on {args.network} netuid={args.netuid} hotkey={wallet.hotkey.ss58_address}")
    while True:
        time.sleep(30)


if __name__ == "__main__":
    main()
