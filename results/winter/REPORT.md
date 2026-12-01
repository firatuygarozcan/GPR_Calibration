# Winter: uncertainty calibration and residual covariance

Generated from the exported tables of this folder by `gpr_calibration.report`. Network `1-LV-semiurb4--2-sw`, source `https://github.com/firatuygarozcan/PhI-GPR` @ `d8f7825` (read only). Git state of this repository at export: `0ca23bc`.

## Split

* Original PhI-GPR training days: 30; GP training days here: 25; calibration days: 5; test days (unchanged): 61.
* Calibration days (block-centre rule): 2016-01-07 (Thu, jan_feb), 2016-01-26 (Tue, jan_feb), 2016-02-13 (Sat, jan_feb), 2016-12-03 (Sat, december), 2016-12-22 (Thu, december).
* Load level of the calibration days within the 30 original training days (percentile of the mean measured active power): 87%, 53%, 17%, 30%, 100%.

## Reproduction of PhI-GPR (per-bus noise, original 30 training days)

| quantity | max \|Δ mean\| | max rel \|Δ std\| | max \|Δ y_true\| |
|---|---|---|---|
| \|V\| [p.u.] | 1.602e-12 | 3.312e-11 | 2.329e-12 |
| θ_rel [°] | 8.754e-11 | 3.742e-10 | 8.924e-11 |

All pre-checks passed: True. Largest difference of any original metric (MAE, RMSE, coverage, PI width; both scopes): 6.569e-12. Details: `reproduction/`.

## GP fits on the 25 training days

| quantity | c | ℓ | min w_i | median w_i | max w_i | log ML |
|---|---|---|---|---|---|---|
| \|V\| [p.u.] | 10.76 | 39.58 | 0.0198 | 0.02393 | 0.0474 | 3.554e+04 |
| θ_rel [°] | 3.313 | 17.67 | 0.01822 | 0.02146 | 0.02541 | 3.313e+04 |

## Variance scaling (calibration days only)

| quantity | a_global | jackknife SE | per-bus weight λ | unshrunk a_i range | CV NLPD raw | CV NLPD global | CV NLPD per-bus | selected |
|---|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | 1.002 | 0.05407 | 0 | 0.878–1.197 | -6.574 | -6.568 | -6.568 | global |
| θ_rel [°] | 1.033 | 0.08222 | 0 | 1.012–1.086 | -1.979 | -1.965 | -1.965 | global |

CV = leave-one-calibration-day-out mean Gaussian NLPD (lower is better). λ = 0 means the day-level jackknife variance of the per-bus log factors explains all between-bus spread, so the per-bus factors collapse to the global one.

## Marginal test metrics (means unchanged; uncertainty raw vs calibrated)

**Scope `unmeasured_only`**

| quantity | model | σ | RMSE | MAE | cov 50 | cov 90 | cov 95 | PI95 width | RMS z | NLPD | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | gp | raw | 4.024e-04 | 2.863e-04 | 0.5241 | 0.8935 | 0.936 | 0.00138 | 1.094 | -6.48 | 2.075e-04 |
| \|V\| [p.u.] | gp | calibrated_global (selected) | 4.024e-04 | 2.863e-04 | 0.5248 | 0.8942 | 0.9363 | 0.001382 | 1.092 | -6.48 | 2.075e-04 |
| \|V\| [p.u.] | gp | calibrated_per_bus | 4.024e-04 | 2.863e-04 | 0.5248 | 0.8942 | 0.9363 | 0.001382 | 1.092 | -6.48 | 2.075e-04 |
| θ_rel [°] | gp | raw | 0.0345 | 0.02575 | 0.5314 | 0.8991 | 0.9395 | 0.128 | 1.031 | -1.978 | 0.01862 |
| θ_rel [°] | gp | calibrated_global (selected) | 0.0345 | 0.02575 | 0.5448 | 0.9079 | 0.9474 | 0.1323 | 0.998 | -1.979 | 0.01864 |
| θ_rel [°] | gp | calibrated_per_bus | 0.0345 | 0.02575 | 0.5448 | 0.9079 | 0.9474 | 0.1323 | 0.998 | -1.979 | 0.01864 |
| \|V\| [p.u.] | bus_mean | raw | 0.002238 | 0.001727 | 0.4647 | 0.9231 | 0.9581 | 0.008293 | 1.013 | -4.773 | 0.001205 |
| \|V\| [p.u.] | ridge | raw | 4.077e-04 | 2.896e-04 | 0.5232 | 0.8932 | 0.9356 | 0.001394 | 1.105 | -6.46 | 2.098e-04 |
| θ_rel [°] | bus_mean | raw | 0.1969 | 0.1541 | 0.5136 | 0.9182 | 0.9549 | 0.788 | 0.9777 | -0.2101 | 0.1088 |
| θ_rel [°] | ridge | raw | 0.03596 | 0.02649 | 0.557 | 0.9137 | 0.9514 | 0.1385 | 1.015 | -1.912 | 0.01927 |

**Scope `all_predicted_buses`**

| quantity | model | σ | RMSE | MAE | cov 50 | cov 90 | cov 95 | PI95 width | RMS z | NLPD | CRPS |
|---|---|---|---|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | gp | raw | 4.068e-04 | 2.900e-04 | 0.5202 | 0.8921 | 0.9352 | 0.001391 | 1.092 | -6.477 | 2.098e-04 |
| \|V\| [p.u.] | gp | calibrated_global (selected) | 4.068e-04 | 2.900e-04 | 0.5209 | 0.8927 | 0.9356 | 0.001394 | 1.09 | -6.478 | 2.098e-04 |
| \|V\| [p.u.] | gp | calibrated_per_bus | 4.068e-04 | 2.900e-04 | 0.5209 | 0.8927 | 0.9356 | 0.001394 | 1.09 | -6.478 | 2.098e-04 |
| θ_rel [°] | gp | raw | 0.03461 | 0.02586 | 0.5306 | 0.8986 | 0.9393 | 0.1284 | 1.032 | -1.975 | 0.01869 |
| θ_rel [°] | gp | calibrated_global (selected) | 0.03461 | 0.02586 | 0.5438 | 0.9074 | 0.9472 | 0.1326 | 0.9983 | -1.976 | 0.01871 |
| θ_rel [°] | gp | calibrated_per_bus | 0.03461 | 0.02586 | 0.5438 | 0.9074 | 0.9472 | 0.1326 | 0.9983 | -1.976 | 0.01871 |
| \|V\| [p.u.] | bus_mean | raw | 0.002314 | 0.001772 | 0.4659 | 0.9226 | 0.9577 | 0.008529 | 1.012 | -4.752 | 0.001237 |
| \|V\| [p.u.] | ridge | raw | 4.124e-04 | 2.935e-04 | 0.5196 | 0.8919 | 0.9353 | 0.001408 | 1.103 | -6.457 | 2.123e-04 |
| θ_rel [°] | bus_mean | raw | 0.1984 | 0.1549 | 0.5162 | 0.9181 | 0.9549 | 0.7942 | 0.9771 | -0.2034 | 0.1095 |
| θ_rel [°] | ridge | raw | 0.03614 | 0.02664 | 0.5561 | 0.9137 | 0.9514 | 0.1391 | 1.015 | -1.908 | 0.01936 |

## Joint 43-bus evaluation (test days)

**Scope `all_predicted_buses` (dimension 43)**

| quantity | model | joint NLPD | energy score | variogram score (p=0.5) | mean m² | E[m²] | χ² cov 50 | χ² cov 95 | KS(χ² PIT) |
|---|---|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | raw σ, independent | -278.5 | 0.00171 | 0.02917 | 51.31 | 43 | 0.6699 | 0.7621 | 0.5059 |
| \|V\| [p.u.] | calibrated σ, independent | -278.5 | 0.001711 | 0.02923 | 51.11 | 43 | 0.6711 | 0.763 | 0.5073 |
| \|V\| [p.u.] | calibrated σ, joint C | -384.5 | 0.00161 | 0.01275 | 16.57 | 43 | 0.9086 | 0.9368 | 0.8391 |
| θ_rel [°] | raw σ, independent | -84.93 | 0.1405 | 7.75 | 45.75 | 43 | 0.7029 | 0.7787 | 0.5728 |
| θ_rel [°] | calibrated σ, independent | -84.97 | 0.1411 | 8.142 | 42.86 | 43 | 0.7152 | 0.7922 | 0.5883 |
| θ_rel [°] | calibrated σ, joint C | -196.2 | 0.1253 | 0.6312 | 5.495 | 43 | 0.9906 | 0.9966 | 0.9465 |

**Scope `unmeasured_only` (dimension 30)**

| quantity | model | joint NLPD | energy score | variogram score (p=0.5) | mean m² | E[m²] | χ² cov 50 | χ² cov 95 | KS(χ² PIT) |
|---|---|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | raw σ, independent | -194.4 | 0.001404 | 0.01488 | 35.88 | 30 | 0.6757 | 0.777 | 0.4861 |
| \|V\| [p.u.] | calibrated σ, independent | -194.4 | 0.001404 | 0.01491 | 35.74 | 30 | 0.6773 | 0.7775 | 0.4874 |
| \|V\| [p.u.] | calibrated σ, joint C | -263.2 | 0.001325 | 0.006165 | 15.33 | 30 | 0.8806 | 0.9196 | 0.7688 |
| θ_rel [°] | raw σ, independent | -59.33 | 0.1167 | 3.901 | 31.9 | 30 | 0.7025 | 0.7912 | 0.5471 |
| θ_rel [°] | calibrated σ, independent | -59.36 | 0.1172 | 4.096 | 29.88 | 30 | 0.7148 | 0.8038 | 0.5635 |
| θ_rel [°] | calibrated σ, joint C | -134.6 | 0.1042 | 0.3066 | 5.042 | 30 | 0.9781 | 0.994 | 0.9145 |

## Differences along lines (test days)

| quantity | model | lines | RMSE | cov 95 | PI95 width | RMS z | NLPD | CRPS |
|---|---|---|---|---|---|---|---|---|
| Δ\|V\| along lines [p.u.] | raw σ, independent | 42 | 5.574e-05 | 0.9998 | 0.001943 | 0.1174 | -6.731 | 1.182e-04 |
| Δ\|V\| along lines [p.u.] | calibrated σ, independent | 42 | 5.574e-05 | 0.9998 | 0.001947 | 0.1172 | -6.729 | 1.184e-04 |
| Δ\|V\| along lines [p.u.] | calibrated σ, joint C | 42 | 5.574e-05 | 0.9894 | 2.290e-04 | 0.5285 | -8.814 | 2.108e-05 |
| Δθ along lines [°] | raw σ, independent | 42 | 0.001268 | 1 | 0.1811 | 0.0265 | -2.162 | 0.01081 |
| Δθ along lines [°] | calibrated σ, independent | 42 | 0.001268 | 1 | 0.1871 | 0.02564 | -2.13 | 0.01117 |
| Δθ along lines [°] | calibrated σ, joint C | 42 | 0.001268 | 0.999 | 0.0184 | 0.2077 | -4.432 | 0.001187 |

The mean difference is identical in all models; only its variance σ_a² + σ_b² − 2ρσ_aσ_b depends on the correlation.

## Residual correlation

| quantity | δ Ledoit-Wolf | δ CV optimum | δ used | min eigenvalue | condition number | median off-diag | min off-diag |
|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | 0.008024 | 0 | 0.008024 | 0.008024 | 4386 | 0.8906 | 0.2958 |
| θ_rel [°] | 0.009126 | 0 | 0.009126 | 0.009126 | 4598 | 0.9854 | 0.9144 |

**Post-hoc sensitivity (test days, not used for any choice)** of the 43-bus joint scores and the line-difference calibration to the shrinkage intensity δ:

| quantity | δ | used | joint NLPD | mean m² (E=43) | χ² cov 95 | line cov 95 | line RMS z | line CRPS |
|---|---|---|---|---|---|---|---|---|
| \|V\| [p.u.] | 0 | no | -452.1 | 152 | 0.4857 | 0.9418 | 1.167 | 1.574e-05 |
| \|V\| [p.u.] | 1.000e-05 | no | -464.7 | 66 | 0.7736 | 0.9471 | 1.109 | 1.578e-05 |
| \|V\| [p.u.] | 1.000e-04 | no | -445.1 | 39.44 | 0.8564 | 0.9558 | 0.9861 | 1.599e-05 |
| \|V\| [p.u.] | 0.001 | no | -415.5 | 25.76 | 0.8986 | 0.9718 | 0.7582 | 1.700e-05 |
| \|V\| [p.u.] | 0.003 | no | -399.5 | 20.87 | 0.9185 | 0.9816 | 0.6366 | 1.846e-05 |
| \|V\| [p.u.] | 0.008024 | yes | -384.5 | 16.57 | 0.9368 | 0.9894 | 0.5285 | 2.108e-05 |
| \|V\| [p.u.] | 0.01 | no | -381.1 | 15.63 | 0.9426 | 0.9907 | 0.5039 | 2.193e-05 |
| \|V\| [p.u.] | 0.03 | no | -363.2 | 11.42 | 0.9715 | 0.9946 | 0.3808 | 2.848e-05 |
| \|V\| [p.u.] | 0.1 | no | -342.2 | 8.261 | 0.9877 | 0.9977 | 0.2634 | 4.285e-05 |
| \|V\| [p.u.] | 0.3 | no | -322 | 6.859 | 0.9925 | 0.9993 | 0.1836 | 6.780e-05 |
| \|V\| [p.u.] | 1 | no | -278.5 | 51.11 | 0.763 | 0.9998 | 0.1172 | 1.184e-04 |
| θ_rel [°] | 0 | no | -338.6 | 33.26 | 0.9062 | 0.9532 | 1.081 | 3.441e-04 |
| θ_rel [°] | 1.000e-05 | no | -307.3 | 23.52 | 0.9312 | 0.963 | 0.9297 | 3.519e-04 |
| θ_rel [°] | 1.000e-04 | no | -272.9 | 16.89 | 0.95 | 0.9783 | 0.6615 | 3.898e-04 |
| θ_rel [°] | 0.001 | no | -236 | 9.19 | 0.9855 | 0.9929 | 0.4068 | 5.604e-04 |
| θ_rel [°] | 0.003 | no | -216.6 | 7.112 | 0.9937 | 0.9968 | 0.2987 | 7.759e-04 |
| θ_rel [°] | 0.009126 | yes | -196.2 | 5.495 | 0.9966 | 0.999 | 0.2077 | 0.001187 |
| θ_rel [°] | 0.01 | no | -194.5 | 5.373 | 0.9971 | 0.9991 | 0.2012 | 0.001233 |
| θ_rel [°] | 0.03 | no | -173.7 | 4.037 | 0.9991 | 0.9998 | 0.1324 | 0.002012 |
| θ_rel [°] | 0.1 | no | -150.2 | 2.98 | 1 | 1 | 0.07816 | 0.003575 |
| θ_rel [°] | 0.3 | no | -128.1 | 2.625 | 1 | 1 | 0.04635 | 0.006138 |
| θ_rel [°] | 1 | no | -84.97 | 42.86 | 0.7922 | 1 | 0.02564 | 0.01117 |

## Physical consistency (test days)

* Ground truth through the ported Ybus model: max |ΔP| = 8.854e-09 MW, max |ΔQ| = 6.329e-09 Mvar (tolerance 1e-6); consumption sign rejected (0.2421 MW). Line formula vs logged `res_line`: max |Δi| = 9.565e-13 kA.
* Nodal mismatch of the GP mean state (identical for raw and calibrated uncertainty): mean |ΔP| = 0.286 kW (unmeasured), 0.08641 kW (measured); mean |ΔQ| = 0.07647 kvar (unmeasured).
* Line loading from the GP mean state: mean |Δloading| = 0.3744 pp, 95th percentile 1.556 pp, max 11.68 pp (max true loading 41.67 %).

Monte Carlo propagation (200 joint state samples per timestep; |V| and θ independent of each other) of the predictive uncertainty to nodal injections and line currents, averaged over buses/lines:

| quantity | group | model | cov 95 | PI95 width | CRPS |
|---|---|---|---|---|---|
| i_ka | line | calibrated σ, independent | 0.2956 | 0.2684 | 0.07907 |
| p_mw | measured | calibrated σ, independent | 1 | 0.2881 | 0.01778 |
| p_mw | reference | calibrated σ, independent | 0.9286 | 0.01425 | 0.002164 |
| p_mw | unmeasured | calibrated σ, independent | 1 | 0.4255 | 0.02626 |
| q_mvar | measured | calibrated σ, independent | 1 | 0.4605 | 0.02845 |
| q_mvar | reference | calibrated σ, independent | 0.9769 | 0.005898 | 6.627e-04 |
| q_mvar | unmeasured | calibrated σ, independent | 1 | 0.6279 | 0.0388 |
| i_ka | line | calibrated σ, joint C | 0.7555 | 0.02717 | 0.006101 |
| p_mw | measured | calibrated σ, joint C | 1 | 0.02661 | 0.001645 |
| p_mw | reference | calibrated σ, joint C | 0.9255 | 0.01424 | 0.002165 |
| p_mw | unmeasured | calibrated σ, joint C | 0.9987 | 0.0392 | 0.002474 |
| q_mvar | measured | calibrated σ, joint C | 1 | 0.0439 | 0.002713 |
| q_mvar | reference | calibrated σ, joint C | 0.9769 | 0.005888 | 6.612e-04 |
| q_mvar | unmeasured | calibrated σ, joint C | 1 | 0.05987 | 0.003704 |
| i_ka | line | raw σ, independent | 0.3001 | 0.2606 | 0.07731 |
| p_mw | measured | raw σ, independent | 1 | 0.2843 | 0.01754 |
| p_mw | reference | raw σ, independent | 0.9206 | 0.0138 | 0.002164 |
| p_mw | unmeasured | raw σ, independent | 1 | 0.4207 | 0.02596 |
| q_mvar | measured | raw σ, independent | 1 | 0.4463 | 0.02757 |
| q_mvar | reference | raw σ, independent | 0.9763 | 0.005847 | 6.615e-04 |
| q_mvar | unmeasured | raw σ, independent | 1 | 0.6087 | 0.03761 |

## Figures

![standardized_residuals.png](figures/standardized_residuals.png)
![bus_coverage.png](figures/bus_coverage.png)
![residual_correlation.png](figures/residual_correlation.png)
![joint_chi2_pit.png](figures/joint_chi2_pit.png)
