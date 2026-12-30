#!/usr/bin/env python3
"""Generate Before-vs-After Hamming-Cluster Anti-Sybil Convergence Chart for VeriOpt v2."""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from adversarial_benchmark import run_suite

OUT_DIR = Path(__file__).resolve().parent / "assets"
OUT_DIR.mkdir(parents=True, exist_ok=True)


def main():
    before = run_suite(use_hamming=False, n_epochs=25)
    after = run_suite(use_hamming=True, n_epochs=25)

    wb = np.asarray(before["weight_history"])
    wa = np.asarray(after["weight_history"])
    epochs = np.arange(1, 26)

    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.3, "axes.titleweight": "bold"})
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.4), dpi=220)

    # Panel A: Before (Exact-Hash Dedup Only) — 1-Bit Sybil Cartel Exploits!
    ax1.plot(epochs, (wb[:, 0] + wb[:, 1]) * 100, color="#0B6E4F", lw=2.3,
             label=f"Honest Solvers: {before['honest_share_pct']:.1f}%")
    ax1.plot(epochs, wb[:, 4:7].sum(axis=1) * 100, color="#B91C1C", lw=2.3, ls="--",
             label=f"1-Bit Flip Sybil Cartel (3 UIDs): {before['sybil_1bit_cartel_share_pct']:.1f}% STOLEN!")
    ax1.set_xlabel("Simulated Epoch")
    ax1.set_ylabel("Simulated Validator Weight (%)")
    ax1.set_title("(a) BEFORE: Naive Exact-Hash Dedup\n(Competitive 1-Bit Sybils Steal Emission)")
    ax1.set_ylim(-3, 106)
    ax1.legend(frameon=False, fontsize=8.4, loc="center right")
    ax1.grid(alpha=0.3, ls="--")

    # Panel B: After (VeriOpt v2 Hamming-Cluster Cap + expm1)
    ax2.plot(epochs, (wa[:, 0] + wa[:, 1]) * 100, color="#0B6E4F", lw=2.4,
             label=f"Honest Solvers: {after['honest_share_pct']:.1f}%")
    ax2.plot(epochs, wa[:, 4:7].sum(axis=1) * 100, color="#B91C1C", lw=2.2, ls="--",
             label=f"1-Bit Flip Sybil Cartel (3 UIDs): {after['sybil_1bit_cartel_share_pct']:.1f}%")
    ax2.plot(epochs, wa[:, 3] * 100, color="#D97706", lw=1.8, ls=":",
             label=f"Exact Solution Thief: {after['final_simulated_weights']['UID_3 (Exact Solution Thief)']*100:.1f}%")
    ax2.set_xlabel("Simulated Epoch")
    ax2.set_ylabel("Simulated Validator Weight (%)")
    ax2.set_title("(b) AFTER: VeriOpt v2 Hamming-Cluster Cap\n(All 1-Bit Sybils & Thieves Crushed to 0.0%)")
    ax2.set_ylim(-3, 106)
    ax2.legend(frameon=False, fontsize=8.4, loc="center right")
    ax2.grid(alpha=0.3, ls="--")

    plt.tight_layout()
    plt.savefig(OUT_DIR / "veriopt_yuma_convergence.png", bbox_inches="tight")
    plt.close()
    print(f"Saved {OUT_DIR / 'veriopt_yuma_convergence.png'} | BEFORE Sybil={before['sybil_1bit_cartel_share_pct']}% -> AFTER Sybil={after['sybil_1bit_cartel_share_pct']}%")


if __name__ == "__main__":
    main()
