"""Two-stage GPR: frozen voltage GP (GP1) + held-out squared-residual GP (GP2).

Separate experiment package. It reuses the network, ground truth, measurement
setup, normalization, GP training and scoring of ``gpr_calibration`` and the
zero-injection input treatment of commit ``e902c52`` (``zero_injection.py``,
byte-identical copy). It does not import or apply the pilot's calibration or
covariance layers or the heteroscedasticity experiment. Protocol:
``results/two_stage_residual_gp/PROTOCOL.md``.
"""
