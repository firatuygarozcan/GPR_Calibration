"""Post-hoc Student-t predictive distribution on top of the frozen 15-day GPR (Model B).

The GPR mean and its predictive variance are reused unchanged from
``experiment/two-stage-residual-gp``. Only the predictive distribution changes:

* ``G``   original Gaussian GPR, ``N(mu, sigma^2)``;
* ``G_c`` Gaussian with one global scale multiplier, ``N(mu, (c sigma)^2)``;
* ``T``   Student-t, ``t_nu(mu, (k sigma)^2)``, predictive SD ``k sigma sqrt(nu / (nu - 2))``.

``c``, ``nu`` and ``k`` are shared by all buses and timesteps and are fitted on
the 15 calibration days only. See ``results/student_t_posthoc/PROTOCOL.md``.
"""
