"""Simulation + DFA pipeline for AD vs. healthy-control connectomes.

For each subject the pipeline
  1. runs a nested Kuramoto simulation on the subject's 96-node
     structural connectome (100 oscillators per node, alpha-band
     node frequencies),
  2. extracts an amplitude envelope per node, and
  3. averages the per-node DFA exponent into one subject-level
     "brain criticality" score.

Group differences are summarised with a Welch t-test, a
Mann-Whitney U test and Cohen's d.

Differences from the original course scripts
--------------------------------------------
* Node frequencies and simulation noise are seeded per subject,
  so runs are reproducible (the originals drew unseeded random
  frequencies, so no two runs were comparable).
* The envelope defaults to the magnitude of the complex node
  signal. The original ``abs(zscore(real))`` recipe is kept as
  ``envelope="legacy"`` for reproduction of the preliminary runs.
* No hard-coded Google Colab / Drive paths; data locations are
  parameters (see ``scripts/run_experiment.py``).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import stats

from .dfa import dfa_exponent
from .simulator import load_kuramoto_fast


@dataclass(frozen=True)
class ExperimentConfig:
    global_coupling: float = 15.0   # L: scales the connectome
    local_coupling: float = 24.2    # K: within-node coupling
    sampling_rate: int = 250        # Hz
    duration_s: float = 600.0       # 10-minute simulation
    n_oscillators: int = 100        # oscillators per node
    frequency_spread: float = 0.5   # Hz around each node frequency
    freq_low: float = 8.0           # alpha band, Hz
    freq_high: float = 12.0
    envelope: str = "magnitude"     # "magnitude" | "legacy"
    use_cuda: bool = False
    seed: int = 42


def simulate_subject(
    connectome: np.ndarray,
    config: ExperimentConfig,
    subject_seed: int,
) -> np.ndarray:
    """Run one subject; returns complex node activity (nodes x time)."""
    connectome = np.asarray(connectome, dtype=float)
    if connectome.ndim != 2 or connectome.shape[0] != connectome.shape[1]:
        raise ValueError(f"Connectome must be square, got {connectome.shape}.")
    n_nodes = connectome.shape[0]

    rng = np.random.default_rng(subject_seed)
    node_frequencies = rng.uniform(
        config.freq_low, config.freq_high, size=n_nodes
    )

    # The course simulator draws oscillator frequencies/phases in __init__,
    # before simulate() seeds its noise -- seed here as well, or
    # identical runs give different scores.
    np.random.seed(subject_seed)
    if config.use_cuda:
        import cupy as cp

        cp.random.seed(subject_seed)

    model = load_kuramoto_fast()(
        n_nodes=n_nodes,
        n_oscillators=config.n_oscillators,
        sampling_rate=config.sampling_rate,
        k_list=[config.local_coupling] * n_nodes,
        weight_matrix=connectome * config.global_coupling,
        frequency_spread=config.frequency_spread,
        node_frequencies=node_frequencies,
        use_cuda=config.use_cuda,
        use_tqdm=False,
    )
    return model.simulate(time=config.duration_s, random_seed=subject_seed)


def subject_dfa(sim_data: np.ndarray, envelope: str = "magnitude") -> float:
    """Mean per-node DFA exponent of a simulated subject."""
    exponents = []
    for node_signal in sim_data:
        if envelope == "magnitude":
            env = np.abs(node_signal)
        elif envelope == "legacy":
            env = np.abs(stats.zscore(node_signal.real))
        else:
            raise ValueError(f"Unknown envelope mode: {envelope!r}")
        exponents.append(dfa_exponent(env))
    return float(np.mean(exponents))


def run_group(
    connectomes: np.ndarray,
    config: ExperimentConfig,
    limit: int | None = None,
    label: str = "group",
) -> list[float]:
    """Subject-level DFA scores for one group."""
    n = len(connectomes) if limit is None else min(limit, len(connectomes))
    scores = []
    for i in range(n):
        print(f"  {label} subject {i + 1}/{n}")
        sim = simulate_subject(
            connectomes[i], config, subject_seed=config.seed + i
        )
        scores.append(subject_dfa(sim, envelope=config.envelope))
    return scores


def compare_groups(ad: list[float], hc: list[float]) -> dict:
    """Welch t-test, Mann-Whitney U and Cohen's d for AD vs. HC."""
    ad_arr, hc_arr = np.asarray(ad, float), np.asarray(hc, float)
    t_stat, t_p = stats.ttest_ind(ad_arr, hc_arr, equal_var=False)
    u_stat, u_p = stats.mannwhitneyu(ad_arr, hc_arr, alternative="two-sided")
    pooled_sd = np.sqrt(
        ((len(ad_arr) - 1) * ad_arr.var(ddof=1)
         + (len(hc_arr) - 1) * hc_arr.var(ddof=1))
        / (len(ad_arr) + len(hc_arr) - 2)
    )
    return {
        "ad_n": int(len(ad_arr)),
        "hc_n": int(len(hc_arr)),
        "ad_mean_dfa": float(ad_arr.mean()),
        "hc_mean_dfa": float(hc_arr.mean()),
        "ad_sd": float(ad_arr.std(ddof=1)),
        "hc_sd": float(hc_arr.std(ddof=1)),
        "welch_t": float(t_stat),
        "welch_p": float(t_p),
        "mannwhitney_u": float(u_stat),
        "mannwhitney_p": float(u_p),
        "cohens_d": float((ad_arr.mean() - hc_arr.mean()) / pooled_sd),
    }
