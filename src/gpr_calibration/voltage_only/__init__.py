"""Diagnostic ablation: voltage-only GPR and input/output normalization (winter |V|).

Model A is the unconstrained 15-day GP1 of the two-stage experiment (P, Q, V inputs, commit 57963f4), reused
without retraining. Models B-E use only the 13 noisy |V| measurements as inputs and differ only in input scaling
(per-feature standardization or raw p.u.) and output scaling (per-output standardization or mean centering).
Everything else is the repository's procedure (``pipeline.fit_gp``). Protocol:
``results/voltage_only_normalization/PROTOCOL.md``.
"""
