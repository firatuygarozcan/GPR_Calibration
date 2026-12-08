"""Exploratory sensitivity experiment: Model B's 15-day GPR with the RBF length scale bounded above by 18.

Reuses the unchanged two-stage modules (``two_stage.config``, ``data``, ``models``, ``evaluation``,
``zero_injection`` from commit 57963f4) and the repository's GP implementation. The only methodological
change is ``length_scale_bounds=(1e-2, 18.0)`` in both optimization stages.
Protocol: ``results/lengthscale_upper_bound_18/PROTOCOL.md``.
"""
