# Protocol deviation in the original winter heteroscedasticity experiment

This document records a violation of the data-separation rule in the original winter experiment
(`experiment/winter-heteroscedasticity`, results in `results/heteroscedastic/winter/`). It also records
what was checked afterwards and what follows for the corrected four-season experiment
(`docs/seasonal_heteroscedasticity_protocol.md`). None of the original code or results was changed. This
document supersedes the transparency note in §7 of `docs/heteroscedasticity_report.md`, which was
incomplete.

## 1. The rule that was violated

The experiment specification (§6.5) required that the variance model be developed and selected on the five
variance-model days only, and that the 61 winter test days be used only for the final evaluation of frozen
models.

## 2. What happened (verified from the session record)

The order of events in the original session:

1. The candidate operating features were defined in `heteroscedastic/variance_model.py`:
   - `operating_features`: `p_sum`, `q_sum`, `v_mean`, `v_spread`, `p_min`;
   - `feature_tensor`: `log_v_lat`.
2. A scratch script (not committed) loaded the stored GP-stage arrays of **both** the variance-model days and
   the **test days**. It printed, for each of the two data sets:
   - descriptive statistics (mean, SD, min, max) of the five operating features, test days included;
   - the correlation matrix of the features (variance-model days);
   - the fraction of test steps outside the variance-model-day range of each feature (0.5–1.8 %);
   - the mean z² of configuration A by quintile of `p_sum`, `v_spread` and `v_mean`, and by 4-hour block of
     the day;
   - the minimum, median and maximum of the daily mean z²;
   - the share of the mean squared error from the daily mean error per bus and from the cross-bus mean error
     per step.
3. Only after this output was the selection grid coded in `heteroscedastic/selection.py`: 10 hand-chosen
   feature sets, the slope-penalty grids, and the one-SE rules.
4. The selection ran on the five variance-model days and chose
   B = `shared|features=v_mean|lam_int=inf|lam_shared=0.1`.
5. The frozen specifications were evaluated on the 61 test days.

The test-day output that was seen (configuration A, ZI GP):

| quantity (test days) | value |
|---|---|
| mean z² by `p_sum` quintile (low → high) | 1.064, 1.041, 1.176, 1.280, 1.353 |
| mean z² by `v_spread` quintile | 1.073, 1.092, 1.199, 1.249, 1.300 |
| mean z² by `v_mean` quintile | 1.751, 1.331, 1.062, 1.037, 0.732 |
| mean z² by 4-h block (00–04 … 20–24 h) | 0.893, 1.000, 1.351, 1.314, 1.392, 1.146 |
| daily mean z², min / median / max | 0.552 / 0.994 / 2.988 |
| MSE share of daily mean error per bus | 0.091 |
| MSE share of cross-bus mean error per step | 0.673 |
| test steps outside the 5-day range | `p_sum` 1.6 %, `q_sum` 0.5 %, `v_mean` 0.9 %, `v_spread` 0.9 %, `p_min` 1.8 % |

The corresponding variance-model-day values were printed beside them (for example, mean z² by `v_mean`
quintile 1.273, 1.554, 0.733, 0.932, 0.521).

## 3. Why the original transparency note was incomplete

Report §7 says that the script "printed the mean z² of configuration A on the test days by quintile of the
candidate features". It omits:

- the test-day feature distributions and the out-of-range fractions;
- the time-of-day breakdown;
- the daily z² range;
- the error-structure shares.

It also does not state that the composition of the feature-set grid (which 10 of the 63 possible subsets
entered) and the penalty grids were written *after* this output. The test-day mean z² by `v_mean` quintile
showed the same monotone pattern that the selection later found on the five days. The choice of `v_mean` can
therefore not be called independent of the test data on the basis of the original record alone.

## 4. Robustness checks on the five variance-model days (no test data)

To separate the influence of the grid composition from the selection itself, the unchanged original
selection code (`heteroscedastic/selection.py`, its own one-SE rules) was re-run in-process with alternative
grids. It used **only** the five variance-model days. The script asserts the day set {7, 26, 44, 338, 357}
and does not load test arrays.

| grid | specs | CV-best class (D1) | selected B | within one SE |
|---|---:|---|---|---:|
| G0 original (10 hand-chosen sets) | 220 | independent, `v_mean`, λ_dev 0.1 | shared, `v_mean`, λ_shared 0.1 | 38 |
| G1 the 6 single features | 132 | independent, `v_mean`, λ_dev 0.1 | shared, `v_mean`, λ_shared 0.1 | 21 |
| G2 all 31 subsets of the 5 operating features | 682 | independent, `v_mean`, λ_dev 0.1 | shared, `v_mean`, λ_shared 0.1 | 133 |
| G3 all 63 subsets of the 6 features | 1386 | partial, `p_sum+v_mean+p_min+log_v_lat`, 10⁻³/10⁻³ | shared, `v_mean`, λ_shared 0.1 | 351 |
| G4 = G3 with slope grids widened to 10⁻⁵…1 | 2520 | as G3 | shared, `v_mean`, **λ_shared 1.0** | 822 |

The penalty path of the selected class (shared slope on `v_mean`, anchored level, five days):

| λ_shared | 10⁻³ | 10⁻² | 10⁻¹ | 1 | 10 |
|---|---:|---:|---:|---:|---:|
| fitted γ (per SD of `v_mean`) | −0.344 | −0.329 | −0.229 | −0.057 | −0.007 |
| mean LODO NLPD | −6.58654 | −6.58729 | **−6.58938** | −6.58137 | −6.57600 |

Findings:

- **Feature and structure.** The selected feature and structure (`v_mean`, shared slope, anchored level) are
  the same for every grid composition, including the exhaustive 63-subset grid that requires no judgement.
  The hand-chosen composition did not determine B.
- **Penalty.** The penalty choice is **not** robust. The original rule took the *largest* penalty within one
  SE of the best. That penalty sat at the upper end of the original grid (0.1). Widening the grid moved it to
  1.0 and shrank the slope four-fold (−0.229 → −0.057). The CV minimum of the path stays at 0.1. The
  selected penalty was thus an artefact of the grid's upper bound combined with a "largest within one SE"
  rule, not a property of the data.
- **Large one-SE sets.** With five folds the one-SE sets are large (38–822 classes). The one-SE standard
  error rests on 5 paired day differences and is itself very uncertain (Chen & Yang 2021).

The G0–G4 numbers above were produced in the audit with the original GP-stage arrays.
`scripts/audit_winter_protocol_deviation.py` re-runs them from the corrected experiment's winter
development artifacts, which contain no test data. Its output is
`results/heteroscedastic_seasonal/protocol/winter_deviation_audit.json`. It reproduces every entry of both
tables exactly: classes, selected labels, one-SE counts (38, 21, 133, 351, 822), slopes and CV NLPD values.
The match shows that the corrected experiment's winter development arrays reproduce the original
variance-model-day arrays at least to the precision shown.

## 5. Assessment

**Verified.**

- The candidate features were defined before the test output was seen.
- The selection was computed on the five variance-model days only.
- No specification, penalty or rule was changed after the test evaluation.
- The feature and structure of B do not depend on the grid composition.

**Not verifiable.**

- Whether the test output influenced how the grid was composed or how the simplicity order was set (both
  were written after it).
- Whether it influenced how strongly `v_mean` was expected to matter. The robustness checks show that it
  did not *determine* the selection, but they cannot undo the fact that the information was available.

**Consequences.**

1. The winter test days have been inspected (features, standardized residuals by operating condition, time
   of day, daily dispersion) and later fully evaluated. They are **not untouched data** for any later
   experiment. Re-running winter under a corrected protocol does **not** remove the original violation: the
   corrected winter result is a re-analysis on previously inspected data and is reported as such.
2. Every insight drawn from the original winter test results is test-derived knowledge for whoever designs a
   later protocol. This includes the reverse-flow and high-PV failure, the time-of-day pattern, the level
   miscalibration and the width redistribution. The corrected protocol therefore does not add candidate
   features suggested by those results (time of day, reverse-flow indicators, PV-specific features). It
   keeps the six features defined before the deviation and states this residual influence as a limitation.
3. The penalty-selection rule is replaced by a rule whose result does not depend on the grid's upper bound.
   The replacement was decided by a synthetic simulation study and by the development-only path above, not
   by test results (`docs/seasonal_heteroscedasticity_protocol.md` §4).

## References

- Chen, Y., Yang, Y. (2021). The one standard error rule for model selection: does it work? *Stats* 4(4),
  868–892. doi:10.3390/stats4040051
- Cawley, G. C., Talbot, N. L. C. (2010). On over-fitting in model selection and subsequent selection bias in
  performance evaluation. *Journal of Machine Learning Research* 11, 2079–2107.
