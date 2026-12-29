"""Loader for the course-provided nested Kuramoto simulator.

The simulator implementation itself was provided as course material
and is **not redistributed in this repository**, because no licence
or permission to publish it was given. Everything else here -- the
experiment design, pipeline, DFA analysis and statistics -- is the
repository author's own work.

To run the full experiment, place the course file you received at
``src/kuramoto_course.py`` (it is git-ignored, so it cannot be
committed by accident). It must provide a ``KuramotoFast`` class with
the interface used in ``src/pipeline.py``::

    model = KuramotoFast(
        n_nodes=..., n_oscillators=..., sampling_rate=...,
        k_list=..., weight_matrix=..., frequency_spread=...,
        node_frequencies=..., use_cuda=..., use_tqdm=...,
    )
    activity = model.simulate(time=..., random_seed=...)
    # activity: complex array, shape (n_nodes, sampling_rate * time + 1)
"""

from __future__ import annotations


def load_kuramoto_fast():
    """Return the course-provided ``KuramotoFast`` class.

    Raises a clear error if the course file has not been placed in
    ``src/`` -- see this module's docstring.
    """
    import importlib.util

    if importlib.util.find_spec(f"{__package__}.kuramoto_course") is None:
        raise ImportError(
            "Course simulator not found. Place the course-provided "
            "kuramoto_course.py in src/ to run simulations; it is not "
            "redistributed with this repository (see src/simulator.py)."
        )
    # Present: import it, letting any missing-dependency error
    # (e.g. tqdm, see requirements.txt) surface as itself.
    from .kuramoto_course import KuramotoFast

    return KuramotoFast
