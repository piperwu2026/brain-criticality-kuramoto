#!/usr/bin/env python3
"""Run the AD vs. healthy-control brain-criticality experiment.

Examples
--------
Quick smoke run (3 subjects per group, 60 s, CPU)::

    python scripts/run_experiment.py --limit 3 --duration 60

Full run as in the original experiment (all subjects, 600 s)::

    python scripts/run_experiment.py --cuda

Connectomes are expected at ``data/ad.npy`` and ``data/hc.npy``
(see ``data/README.md``); they are not distributed with this repo.
Outputs (per-subject CSV, summary JSON, boxplot) go to ``results/``.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.pipeline import ExperimentConfig, compare_groups, run_group


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ad", default="data/ad.npy")
    parser.add_argument("--hc", default="data/hc.npy")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--limit", type=int, default=None,
                        help="subjects per group (default: all)")
    parser.add_argument("--duration", type=float, default=600.0,
                        help="simulation length in seconds")
    parser.add_argument("--local-coupling", type=float, default=24.2,
                        help="K, within-node coupling")
    parser.add_argument("--global-coupling", type=float, default=15.0,
                        help="L, connectome scaling")
    parser.add_argument("--envelope", choices=["magnitude", "legacy"],
                        default="magnitude")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cuda", action="store_true",
                        help="run on GPU via CuPy (much faster)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    config = ExperimentConfig(
        global_coupling=args.global_coupling,
        local_coupling=args.local_coupling,
        duration_s=args.duration,
        envelope=args.envelope,
        use_cuda=args.cuda,
        seed=args.seed,
    )

    ad_data = np.load(args.ad)
    hc_data = np.load(args.hc)
    print(f"AD connectomes: {ad_data.shape}   HC connectomes: {hc_data.shape}")

    print("Processing Alzheimer's group...")
    ad_scores = run_group(ad_data, config, limit=args.limit, label="AD")
    print("Processing healthy-control group...")
    hc_scores = run_group(hc_data, config, limit=args.limit, label="HC")

    summary = compare_groups(ad_scores, hc_scores)
    print("\n--- RESULTS ---")
    print(f"AD mean DFA: {summary['ad_mean_dfa']:.4f} "
          f"(n={summary['ad_n']}, SD={summary['ad_sd']:.4f})")
    print(f"HC mean DFA: {summary['hc_mean_dfa']:.4f} "
          f"(n={summary['hc_n']}, SD={summary['hc_sd']:.4f})")
    print(f"Welch t-test p = {summary['welch_p']:.4f}   "
          f"Mann-Whitney p = {summary['mannwhitney_p']:.4f}   "
          f"Cohen's d = {summary['cohens_d']:.3f}")

    outdir = Path(args.outdir)
    (outdir / "figures").mkdir(parents=True, exist_ok=True)

    with open(outdir / "subject_dfa_scores.csv", "w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["group", "subject_index", "mean_dfa_exponent"])
        for group, scores in (("AD", ad_scores), ("HC", hc_scores)):
            for i, score in enumerate(scores):
                writer.writerow([group, i, f"{score:.6f}"])

    with open(outdir / "summary.json", "w") as fh:
        json.dump({"config": asdict(config), "summary": summary}, fh, indent=2)

    fig, ax = plt.subplots(figsize=(6, 5))
    ax.boxplot([ad_scores, hc_scores])
    ax.set_xticklabels(["Alzheimer's (AD)", "Healthy controls (HC)"])
    ax.set_title(f"Brain criticality (DFA) comparison "
                 f"(Welch p = {summary['welch_p']:.3f})")
    ax.set_ylabel("Average DFA exponent")
    fig.tight_layout()
    fig.savefig(outdir / "figures" / "dfa_comparison.png", dpi=200)
    print(f"\nWrote results to {outdir}/")


if __name__ == "__main__":
    main()
