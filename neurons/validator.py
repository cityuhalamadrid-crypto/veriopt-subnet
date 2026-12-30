#!/usr/bin/env python3
"""
VeriOpt Subnet v2 — Validator Neuron (Testnet & Local Mode).
Uses unpredictable chain block-hash entropy per epoch, measures individual
per-miner commit arrival times, runs Hamming-cluster anti-Sybil scoring,
and submits normalized weights to Subtensor.
"""

from __future__ import annotations

import argparse
import asyncio
import time

import numpy as np

from veriopt.incentive import IncentiveEngine
from veriopt.problem_gen import generate_epoch_task
from veriopt.protocol import CommitResponse, RevealResponse
from veriopt.synapse import HAS_BITTENSOR, VeriOptCommitSynapse, VeriOptRevealSynapse


def run_local_testnet_loop(n_epochs: int = 3) -> None:
    from neurons.miner import VeriOptMiner
    hk = "local-miner-0"
    miner = VeriOptMiner(hotkey=hk, steps=1200, seed=42)
    engine = IncentiveEngine(n_miners=1)
    for ep in range(1, n_epochs + 1):
        task = generate_epoch_task(epoch=ep)
        c_syn = VeriOptCommitSynapse(
            epoch=task.epoch, task_id=task.task_id, n_vars=task.n_vars,
            weights=task.weights, capacity=task.capacity,
            linear_rewards=task.linear_rewards, quadratic_synergy=task.quadratic_synergy,
        )
        t0 = time.perf_counter()
        c_out = miner.handle_commit(c_syn)
        arr = time.perf_counter() - t0
        t1 = time.perf_counter()
        r_out = miner.handle_reveal(VeriOptRevealSynapse(epoch=task.epoch, task_id=task.task_id))
        rev_dt = time.perf_counter() - t1
        commits = {0: CommitResponse(0, hk, task.task_id, c_out.commitment_hash, arr)}
        reveals = {0: RevealResponse(0, hk, task.task_id, r_out.solution, r_out.salt, r_out.claimed_obj, rev_dt)}
        res, weights = engine.score_epoch(task, commits, reveals)
        print(f"[Epoch {ep}] baseline={task.baseline_obj:.2f} | verified={res[0].verified_obj:.2f} "
              f"| impr=+{res[0].improvement_over_baseline:.2f} | weight={weights[0]:.4f}")


async def _query_individually(dendrite, axons, synapse_factory, timeout: float):
    """Query each axon concurrently and record its individual validator-measured arrival time."""
    async def one(uid: int, axon):
        t0 = time.perf_counter()
        resp = await dendrite.forward(axons=axon, synapse=synapse_factory(), timeout=timeout)
        return uid, resp, time.perf_counter() - t0
    return await asyncio.gather(*(one(i, ax) for i, ax in enumerate(axons)))


def main():
    parser = argparse.ArgumentParser(description="VeriOpt v2 Bittensor Validator Neuron")
    parser.add_argument("--netuid", type=int, default=1)
    parser.add_argument("--subtensor.network", dest="network", default="test")
    parser.add_argument("--wallet.name", dest="wallet_name", default="validator")
    parser.add_argument("--wallet.hotkey", dest="hotkey", default="default")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--local-smoke", action="store_true")
    args = parser.parse_args()

    if args.local_smoke or not HAS_BITTENSOR:
        run_local_testnet_loop(n_epochs=args.epochs)
        return

    import bittensor as bt
    wallet = bt.wallet(name=args.wallet_name, hotkey=args.hotkey)
    subtensor = bt.subtensor(network=args.network)
    metagraph = subtensor.metagraph(args.netuid)
    dendrite = bt.dendrite(wallet=wallet)
    engine = IncentiveEngine(n_miners=len(metagraph.uids))

    epoch = 1
    while True:
        metagraph.sync(subtensor=subtensor)
        if len(metagraph.uids) != engine.n_miners:
            engine = IncentiveEngine(n_miners=len(metagraph.uids))
        block_hash = str(subtensor.get_block_hash())
        task = generate_epoch_task(epoch=epoch, block_entropy=block_hash)

        c_res = asyncio.run(_query_individually(
            dendrite, metagraph.axons,
            lambda: VeriOptCommitSynapse(
                epoch=task.epoch, task_id=task.task_id, n_vars=task.n_vars,
                weights=task.weights, capacity=task.capacity,
                linear_rewards=task.linear_rewards, quadratic_synergy=task.quadratic_synergy,
            ),
            task.commit_deadline_sec,
        ))
        r_res = asyncio.run(_query_individually(
            dendrite, metagraph.axons,
            lambda: VeriOptRevealSynapse(epoch=task.epoch, task_id=task.task_id),
            task.reveal_deadline_sec,
        ))

        commits, reveals = {}, {}
        for uid, cr, arr in c_res:
            if cr and cr.commitment_hash:
                commits[uid] = CommitResponse(uid, metagraph.hotkeys[uid], task.task_id, cr.commitment_hash, arr)
        for uid, rr, rdt in r_res:
            if rr and rr.solution is not None and rr.salt is not None:
                reveals[uid] = RevealResponse(uid, metagraph.hotkeys[uid], task.task_id, rr.solution, rr.salt, rr.claimed_obj or 0.0, rdt)

        _, weights = engine.score_epoch(task, commits, reveals)
        uids = np.arange(len(weights), dtype=np.int64)
        ok, msg = subtensor.set_weights(wallet=wallet, netuid=args.netuid, uids=uids, weights=weights, wait_for_inclusion=False)
        print(f"[Testnet Epoch {epoch}] set_weights ok={ok} ({msg}) top={weights.max():.4f}")
        epoch += 1
        time.sleep(15)


if __name__ == "__main__":
    main()
