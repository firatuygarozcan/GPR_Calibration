**Question.** The task was to see whether a second GP (GP2) gives a better uncertainty than the original GPR σ. GP2 learns the input-dependent expected squared prediction error of a frozen per-output-noise GPR (GP1) from days GP1 never saw. The setting is winter, |V| at all 43 non-reference buses, with zero-injection P/Q fixed at exact zeros.

**Answer on the 61 test days: no.** Model C (GP1 mean, GP2 variance) is worse calibrated and scores worse than Model B (the same mean with GP1's own predictive σ):

- **Pooled, all scopes.** C loses on every pre-registered criterion: NLPD, CRPS, RMS z, coverage and daily calibration.
- **Per bus.** C beats B on 0 of 43 buses for each of NLPD, CRPS, cov95 and RMS z.
- **Bootstrap.** The day-block bootstrap intervals for C − B exclude zero, with C worse, for all four summary metrics.

B is already close to marginally calibrated: RMS z 1.08 and 95 % coverage 0.938, against 0.877 for C.

Two mechanisms explain the result:

1. **Non-positive GP2 means.**
   - The GP2 mean is ≤ 0 for 3.06 % of test predictions. Every bus is affected (1.2 %–10.4 %) and so is every day.
   - The pre-registered numerical floor turns these predictions into σ ≈ 2·10⁻⁷ p.u.
   - That gives C a pooled mean NLPD of 3.7·10⁴ nats (B: −6.47) and an RMS z of 273.
2. **Over-dispersion.** With the floored predictions removed, C is still overconfident:
   - RMS z 1.50 against 1.08, and NLPD −6.04 against −6.46.
   - Within a bus, σ_C varies by a factor of 3.4 (P95/P5), while the realized RMSE changes by only 1.8× across C's σ deciles.
   - In its lowest-σ decile, C predicts an RMS σ of 1.31·10⁻⁴ p.u. against a realized RMSE of 3.15·10⁻⁴ p.u.

**What GP2 does contribute.** σ_C does carry some information about the size of the error, more than the almost constant GPR σ:

- The within-bus Spearman correlation of σ with |error| has a median of 0.14 for C, against 0.05 for B and 0.08 for A. C is higher than B on 34 of 43 buses.
- In pairs of timesteps with near-identical means at the same bus, the larger σ_C points to the larger error in 53.3 % of pairs (B: 50.0 %). The realized error ratio rises steadily with C's σ ratio.

But C's σ ratios exaggerate the error ratios by far: in pairs where σ_C differs by 2× or more, it predicts an RMS ratio of 3.1 against a realized 1.25. So GP2 adds **more variability than information**, and its uncertainty is **not better calibrated**.

**Smaller results.**
- Halving GP1's training data (Model B against Model A on 30 days) costs 3.3 % RMSE and 2.5 % CRPS, while B is marginally better calibrated than A.
- Training GP2 takes 76 s, against 18 s for GP1.

The test period had been examined in earlier experiments of this repository, so these results are exploratory.
