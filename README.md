# Brain Criticality in Alzheimer's Disease: Kuramoto Simulation + DFA

**Shiyu Wu** · MSc student in Signal Processing and Data Science, Aalto University

Does Alzheimer's disease change how "critical" brain dynamics are — the
balance between order and disorder that healthy brains are thought to sit
near? This project tests that idea *in silico*: it simulates whole-brain
oscillatory activity on each subject's structural connectome with a nested
Kuramoto model, then measures the temporal scaling (criticality) of the
simulated activity with detrended fluctuation analysis (DFA), and compares
Alzheimer's disease (AD) subjects against healthy controls (HC).

![Preliminary DFA comparison](results/figures/dfa_comparison_preliminary.png)

## Headline result (preliminary)

In the preliminary runs, the two groups were **not significantly
different**: mean DFA exponents were nearly identical between AD and HC
(t-test *p* ≈ 0.73 in one run, *p* ≈ 0.75 in a second run at a different
coupling). In other words, at these model parameters the simulated
criticality measure does not separate the groups — a negative result that
points to the parameter regime and the envelope/DFA recipe, rather than
the connectomes, as the limiting factor. See
[`results/README.md`](results/README.md) for exactly what was run, why the
two preliminary figures are on different scales, and what I would change
next. I would rather show that analysis honestly than over-claim a
clinical finding from a course-scale simulation.

## Method

| Stage | Detail |
|---|---|
| Data | Structural connectomes, 96 regions: **46 AD** and **42 HC** subjects (`ad.npy`: 46×96×96, `hc.npy`: 42×96×96). Data files are not distributed here — see [`data/README.md`](data/README.md). |
| Model | Nested Kuramoto model: 96 nodes × 100 oscillators, node frequencies in the alpha band (8–12 Hz, ±0.5 Hz spread), local coupling *K* = 24.2, connectome scaled by global coupling *L* = 15, sampled at 250 Hz. A 600 s run produces a 96 × 150 001 complex activity matrix (≈2.5 min on a Colab T4 GPU). |
| Criticality | Per node: amplitude envelope → DFA scaling exponent α (implemented from scratch in [`src/dfa.py`](src/dfa.py), validated on white noise α≈0.5 and random walks α≈1.5). Subject score = mean α over the 96 nodes. |
| Statistics | Welch's t-test, Mann–Whitney U, and Cohen's *d* ([`src/pipeline.py`](src/pipeline.py)). |

## Repository layout

```
src/
  simulator.py         Loader for the course simulator (not redistributed, see below)
  dfa.py               DFA exponent, from scratch, with sanity checks
  pipeline.py          Subject simulation, envelope + DFA, group statistics
scripts/
  run_experiment.py    CLI: run AD vs. HC, write CSV + JSON + boxplot
notebooks/
  01_exploration.ipynb Cleaned-up exploration notebook (no Colab paths)
tests/
  test_dfa_and_pipeline.py   DFA sanity + tiny end-to-end smoke test
results/
  figures/             Preliminary-run figures
  README.md            What the preliminary runs do and do not show
data/
  README.md            Expected data format (files not included)
```

## Quick start

```bash
pip install -r requirements.txt

# sanity checks (DFA on synthetic signals + tiny simulation)
python tests/test_dfa_and_pipeline.py

# place the course-provided kuramoto_course.py in src/ (see
# src/simulator.py) and ad.npy / hc.npy in data/, then a quick run:
python scripts/run_experiment.py --limit 3 --duration 60

# full run (all 88 subjects, 600 s each — use a GPU):
python scripts/run_experiment.py --cuda
```

Useful flags: `--local-coupling` (*K*), `--global-coupling` (*L*),
`--duration`, `--seed`, `--envelope {magnitude,legacy}`. Every run writes
`results/subject_dfa_scores.csv`, `results/summary.json` (including the
full config, so runs are reproducible) and a boxplot.

## What I fixed when organising this project

The original course scripts worked on Colab but were not reproducible.
This repository keeps the experiment design and fixes:

- **Broken import** — the DFA script was named `noldds.py` and imported
  itself instead of the `nolds` library. DFA is now implemented directly,
  with tests against signals whose α is known.
- **Unseeded randomness** — node frequencies were drawn fresh each run, so
  group comparisons mixed subject effects with run-to-run noise. Seeds are
  now fixed per subject.
- **Hard-coded Colab/Drive paths** — replaced by CLI arguments.
- **Envelope recipe** — the original `abs(zscore(real))` envelope is kept
  as `--envelope legacy`; the default is now the magnitude of the complex
  node signal.
- **Statistics** — Welch's test (unequal group sizes/variances),
  Mann–Whitney U and an effect size, instead of a single t-test p-value.

## Limitations & next steps

- Preliminary runs used short/partial configurations; the full
  88-subject × 600 s run with the fixed pipeline is the immediate next step.
- *K* = 24.2 and *L* = 15 were taken from the course guidance, not fitted.
  A sweep over (*K*, *L*) to find the critical regime (where α and
  susceptibility peak) is the scientifically interesting follow-up — group
  differences, if any, should be largest near criticality.
- One DFA number per subject discards spatial information; per-node α maps
  and node-wise group tests would show *where* dynamics differ.
- Simulation ≠ measurement: any group effect here is a hypothesis about
  the connectomes, to be checked against real EEG/MEG DFA studies.

## Attribution

The nested Kuramoto simulator was provided as course material. Because
no licence or permission to publish it was given, it is **not included
in this repository**; `src/simulator.py` documents the interface it
must provide and where to place your own copy. The experiment design,
data handling, DFA implementation, pipeline, statistics and analysis
in this repository are mine. The connectome data likewise came with
the course and is not redistributed here.
