"""Smoke tests: DFA sanity checks + a tiny end-to-end simulation.

Run with:  python -m pytest tests/ -q
(or plain: python tests/test_dfa_and_pipeline.py)
"""

import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.dfa import dfa_exponent
from src.pipeline import ExperimentConfig, compare_groups, simulate_subject, subject_dfa


def test_dfa_white_noise_is_about_one_half():
    rng = np.random.default_rng(0)
    alpha = dfa_exponent(rng.standard_normal(50_000))
    assert 0.4 < alpha < 0.6, alpha


def test_dfa_random_walk_is_about_one_and_a_half():
    rng = np.random.default_rng(0)
    alpha = dfa_exponent(np.cumsum(rng.standard_normal(50_000)))
    assert 1.3 < alpha < 1.7, alpha


def test_tiny_simulation_and_subject_score():
    # The course simulator is not redistributed with this repo
    # (see src/simulator.py); skip when it has not been placed in src/.
    import importlib.util
    if importlib.util.find_spec("src.kuramoto_course") is None:
        print("Skipping simulation test: course simulator not present.")
        return
    rng = np.random.default_rng(1)
    n_nodes = 8
    connectome = rng.random((n_nodes, n_nodes))
    connectome = (connectome + connectome.T) / 2
    np.fill_diagonal(connectome, 0.0)

    config = ExperimentConfig(duration_s=4.0, n_oscillators=10)
    sim = simulate_subject(connectome, config, subject_seed=7)
    assert sim.shape == (n_nodes, 4 * config.sampling_rate + 1)

    score = subject_dfa(sim)
    assert np.isfinite(score)


def test_compare_groups_keys():
    summary = compare_groups([0.9, 1.0, 1.1], [0.8, 0.85, 0.95])
    for key in ("ad_mean_dfa", "hc_mean_dfa", "welch_p",
                "mannwhitney_p", "cohens_d"):
        assert key in summary


if __name__ == "__main__":
    test_dfa_white_noise_is_about_one_half()
    test_dfa_random_walk_is_about_one_and_a_half()
    test_tiny_simulation_and_subject_score()
    test_compare_groups_keys()
    print("All smoke tests passed.")
