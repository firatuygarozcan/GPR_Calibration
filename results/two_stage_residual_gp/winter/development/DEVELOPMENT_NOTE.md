# Development-stage observations (recorded before the test stage)

Written after the development stage (`frozen_record.json`) and **before** any
test-day matrix was built or any test prediction computed. Data used:
the 15 residual days (GP2 training, in sample for GP2) and the 15 GP1 days
(inputs GP2 never saw; their GP1 predictions are in sample for GP1, so only
the GP2 mean on them is used here, as a positivity diagnostic).

1. **GP1 / Model B is already close to marginally calibrated out of sample.**
   On the residual days (never seen by GP1) the RMS z of the original GPR
   uncertainty is 0.92-1.09 per bus. Any gain of C over B therefore has to come
   mainly from the input dependence of the variance, not from its level.
2. **GP2 hyperparameters.** Type-II ML gives a shared length scale
   `l2 = 2.07` on ~39 standardized input dimensions (GP1: `l = 37`), i.e. a
   kernel that correlates only very similar operating points (mostly
   neighbouring timesteps). The per-output noise level is at or near its
   lower bound (`<= 2e-4`; exactly the bound 1e-8 for buses 35-38 and 41-43)
   for 15 of the 43 buses (4, 6, 10, 13, 24, 30, 35-43); for these buses GP2
   interpolates its training squared residuals (in-sample RMS z of C = 1.000
   by construction). For the other 28 buses the noise share is 0.18-0.30.
3. **Squared residuals are heavy-tailed** (max / mean of `z` per bus 21-82).
4. **Non-positive GP2 means.** On the GP1-day inputs the GP2 mean is <= 0 for
   1 654 of 61 920 predictions (2.7 %; per bus 0.7-9.4 %, every bus affected,
   every day affected, 0.9-5.3 % per day); in sample on the residual days for
   279 (0.45 %). The mechanism is the GP smoother's overshoot: most squared
   residuals lie far below their bus mean, and the weights of several highly
   correlated neighbours can sum to more than one.
5. **Expected consequence for the test stage.** The pre-registered floor
   (`sigma = 1e-4 * s1_i`, about 2e-7 p.u., three orders of magnitude below the
   typical error) will be active on a few per cent of the test predictions.
   Each such prediction has |z| of order 10^3 and an NLPD of order 10^6 nats,
   so the pooled mean NLPD of C will be dominated by them, and those
   predictions will not be covered by any interval.

**Decision.** No change to the protocol. The GP2 architecture, the floor and
all evaluation choices stay as pre-registered; changing them now would be a
post-hoc kernel or calibration adjustment that the task excludes. The
pre-registered sensitivity (NLPD with floor-active predictions removed for all
models), the median NLPD, CRPS, coverage and the rank-based analyses
(Spearman, matched-pair concordance, within-bus calibration curves) will show
how C behaves apart from the floored predictions.
