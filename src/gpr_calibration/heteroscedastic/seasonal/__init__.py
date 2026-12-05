"""Corrected, four-season heteroscedasticity experiment (|V| only).

Two strictly separated phases:

* ``development`` -- uses only the 25 GP-training days and the 5 variance-model
  days of a season; selects and fits the residual-variance models under the
  frozen protocol (``protocol.py``) and writes frozen artifacts;
* ``evaluation`` -- refuses to run unless the frozen artifacts of all four
  seasons are committed unchanged in git; only then builds test data.

The winter experiment of ``gpr_calibration.heteroscedastic`` (results in
``results/heteroscedastic/winter``) is kept unchanged for comparison.
"""
