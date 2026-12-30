# VeriOpt Subnet v2 — Proof of Feasibility & Objective Value on Bittensor

> **Bittensor Global Hackathon (HackQuest 2026–2027) — Subnet Track ($11,000 Pool)**  
> **Core Thesis:** Turn Bittensor's hardest mechanism-design problem (subjective judging & near-duplicate Sybil farming) into a **deterministic, cryptographically verifiable combinatorial optimization market** where solving is NP-hard and verification takes `<1 ms` in $O(n^2)$ time.

![VeriOpt v2 Before-vs-After Hamming-Cluster Anti-Sybil Convergence](assets/veriopt_yuma_convergence.png)

## Why VeriOpt v2?
Most AI subnets suffer from **validator subjectivity**, **reward hacking**, and **1-bit perturbation Sybil attacks** (where a cartel copies a strong miner's solution, flips 1 bit to dodge exact-hash deduplication, and farms multiplied emissions). Industrial optimization problems—cloud GPU scheduling, renewable grid dispatch, vehicle routing, and QUBO—offer a strict mathematical asymmetry:
- **Hard to Solve (Miners):** Finding high-objective feasible solutions to capacitated Quadratic Knapsack / QUBO instances requires genuine algorithmic search (Simulated Annealing, Tabu Search, MILP, GNN-guided heuristics).
- **Deterministic & Exact to Verify (Validators):** Checking capacity feasibility $\sum w_i x_i \le C$ and exact objective value $f(x) = c^\top x + \frac{1}{2} x^\top Q x$ is **100% deterministic, zero-oracle, and runs in `<1 ms`** (*Proof of Feasibility & Objective Value*—no unproven claim of global optimality).

## Codex-Hardened Incentive Mechanism (`veriopt/incentive.py`)
1. **Unpredictable Chain-Entropy Challenges (`veriopt/problem_gen.py`):** Each epoch derives its instance from unpredictable runtime/chain entropy (e.g., Bittensor `subtensor.get_block_hash()`), preventing precomputation.
2. **Context-Bound Two-Phase Commit-Reveal (`veriopt/protocol.py`, `veriopt/synapse.py`):** Commitments bind `SHA256(epoch || task_id || miner_hotkey || solution || salt)` with individual validator-measured commit arrival times and strict commit/reveal deadlines.
3. **Hamming-Distance Near-Duplicate Cluster Cap (`d_H <= max(2, 0.08*n)`):** Connected-component clustering caps aggregate reward per solution neighborhood to a single leader—crushing both exact clones and competitive 1-bit-flip Sybil cartels.
4. **Zero-Anchored `expm1` Scoring + Zero-Score Inactivity Burn:** Eliminates softmax leakage on near-zero improvements and burns epoch weights (`all-zero`) whenever no miner beats the validator baseline, preventing stale miners from retaining 100% normalized EMA weight while inactive.

## 25-Epoch Competitive Adversarial Benchmark (`adversarial_benchmark.py`)
*(Simulated validator weights across 25 fresh 48-variable QUBO epochs, `+13.00%` average honest gain over validator greedy baseline; live Yuma consensus pending testnet deployment.)*

| Miner UID & Archetype | BEFORE (Exact-Hash Dedup Only) | AFTER (VeriOpt v2 Hamming-Cluster Cap) |
| :--- | :---: | :---: |
| **UID 0 — Honest SA Solver** | 0.5778 (57.78%) | **1.0000 (100.00%)** |
| **UID 1 — Honest Local-Swap** | 0.0000 | 0.0000 |
| **UID 2 — Lazy Baseline Copier** | 0.0000 | **0.0000** |
| **UID 3 — Exact Solution Thief** | 0.0000 | **0.0000** |
| **UID 4–6 — Competitive 1-Bit-Flip Sybil Cartel (3 UIDs)** | **0.4222 (42.22% STOLEN!)** | **0.0000 (CRUSHED)** |
| **UID 7 — Infeasible Capacity Spammer** | 0.0000 | **0.0000** |

## Quickstart (Local CI & Bittensor Testnet)
```bash
# 1. Run all 5 unit & adversarial mechanism tests
PYTHONPATH=. python3 -m unittest discover -s tests -v

# 2. Run 25-epoch Before-vs-After competitive benchmark & regenerate chart
PYTHONPATH=. python3 adversarial_benchmark.py
PYTHONPATH=. python3 generate_charts.py

# 3. Local Miner / Validator smoke check (no TAO required)
PYTHONPATH=. python3 neurons/miner.py --local-smoke
PYTHONPATH=. python3 neurons/validator.py --local-smoke --epochs 3

# 4. Deploy to Bittensor Testnet (requires bittensor SDK + testnet TAO wallet)
pip install -r requirements.txt
PYTHONPATH=. python3 neurons/miner.py --netuid <YOUR_NETUID> --subtensor.network test --wallet.name miner --wallet.hotkey default
PYTHONPATH=. python3 neurons/validator.py --netuid <YOUR_NETUID> --subtensor.network test --wallet.name validator --wallet.hotkey default
```
