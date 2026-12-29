# Data

Place the connectome files here before running the experiment:

```
data/ad.npy   # Alzheimer's disease subjects
data/hc.npy   # healthy controls
```

Expected format (as used in the original experiment):

| File | Shape | Contents |
|---|---|---|
| `ad.npy` | (46, 96, 96) | 46 subjects, symmetric 96×96 structural connectomes, zero diagonal |
| `hc.npy` | (42, 96, 96) | 42 subjects, same format |

The `.npy` files are **not included in this repository**: they were
provided as course material, and I do not have confirmation that they may
be redistributed publicly. `*.npy` is git-ignored so they cannot be
committed by accident. If you have the course data, drop the files in
here and run `python scripts/run_experiment.py` from the repository root.
