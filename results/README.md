# Preliminary results — read this before quoting the figures

These figures come from the original course runs (Google Colab, Tesla T4),
before the pipeline in this repository was cleaned up. They are kept as a
record of the exploratory stage, **not** as final results.

## The two runs

| Figure | What it shows | Result |
| --- | --- | --- |
| <img src="figures/dfa_comparison_preliminary.png" width="320" alt="Preliminary DFA comparison"> | Mean DFA exponent per subject, AD vs. HC | AD ≈ 0.017, HC ≈ 0.017, t-test *p* = 0.7279 |
| <img src="figures/dfa_comparison_k25.png" width="320" alt="K25 DFA comparison"> | A second run (file name suggests *K* ≈ 25) | α ≈ 0.215 in both groups, *p* = 0.7509 |

A single-subject check confirmed the simulation itself runs as intended:
600 s at 250 Hz on a 96-node connectome produced a 96 × 150 001 activity
matrix in about 2 min 31 s on the Colab GPU.


## Why the two figures are on different scales

The absolute α values differ by more than 10× between runs (≈0.017 vs.
≈0.215), and both are far below the α ≈ 0.5–1.0 range typical for
amplitude-envelope DFA. That inconsistency — together with unseeded node
frequencies, an envelope defined as `abs(zscore(real))`, and ambiguity in
the original notebooks between 60 s test runs and 600 s runs — means the
absolute values should not be interpreted physiologically. What *is*
consistent across both runs is the comparison: **no significant AD vs. HC
difference** (*p* ≈ 0.73 and *p* ≈ 0.75).

## What a trustworthy run needs

1. The fixed pipeline in this repo (seeded frequencies, magnitude
   envelope, tested DFA implementation, config saved with the results).
2. All 46 AD + 42 HC subjects at the full 600 s duration.
3. A (*K*, *L*) sweep to check whether the chosen parameters sit anywhere
   near the model's critical regime — if the model is deep in an ordered
   or disordered phase, no group difference should be expected there.

Until then, the honest summary is: *the simulation pipeline works end to
end, and at the parameters tried so far it does not separate AD from HC.*
