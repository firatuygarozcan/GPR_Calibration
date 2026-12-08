**Most likely heteroscedastic GP (MLHGP; Kersting, Plagemann, Pfaff & Burgard, ICML 2007, pp. 393–400).**
GP1 is fitted to the training data; at every *training* input a log noise
level is estimated from samples of GP1's predictive distribution; GP2 is
fitted to these log noise levels; a heteroscedastic GP is refitted with GP2's
noise predictions and the procedure is iterated in an EM-like fashion. The
authors note that, like hard EM, it is not guaranteed to improve the
likelihood and can oscillate.

**IMLHGP (Zhang & Ni, "Improved Most Likely Heteroscedastic Gaussian Process
Regression via Bayesian Residual Moment Estimator", IEEE Trans. Signal
Process. 68, 3450–3460, 2020, doi:10.1109/TSP.2020.2997940).** Same two-GP
scheme ("the first GP for recovering the unknown function and the second GP
for modeling the input-dependent noise"). The abstract states that MLHGP
pursues "an empirical estimate of the noise level which is provably biased in
most of local noise cases"; IMLHGP instead elicits "the approximately unbiased
noise estimate … from Bayesian residuals by the method of moments", avoids the
EM-like iteration and "requires only standard GP learnings to be performed
twice". Search-indexed excerpts indicate that the Bayesian residual treats the
residual at a training point as a random quantity, that the variants differ in
the order of the residual moment (IMLHGP2: second moment, i.e. squared
residual), and that a correction factor links the moment to the noise level.
The noise estimates are formed at the training inputs of GP1, i.e. in sample.

**Probabilistic reframing (Hernández-Orallo, "Probabilistic Reframing for
Cost-Sensitive Regression", ACM TKDD 8(4), art. 17, 2014,
doi:10.1145/2641758).** A crisp regression model is turned into a normal
conditional density whose mean is the crisp prediction; "lightweight
'enrichment' methods … produce good estimates of the conditional variance",
which are then used for an "instance-dependent optimisation of the expected
loss" (cost-sensitive reframing). Excerpts of the preprint (arXiv:1211.1043)
describe residual-based enrichment as a second, univariate regression of the
residuals on the predicted output, with residuals taken from a training or a
validation set.

**What this experiment is, and is not.** It is **not** a reproduction of
IMLHGP2. It shares the two-GP structure and the use of the squared residual,
but:

| | IMLHGP2 (Zhang & Ni) | This experiment |
|---|---|---|
| Residuals | at GP1's own training inputs (in sample) | on 15 days GP1 never saw (split sample) |
| Residual definition | Bayesian residual (accounts for GP1's posterior uncertainty), moment + correction factor | plain squared error `(y − μ1)²`, no correction factor |
| GP2 target | input-dependent **noise level** (aleatoric) | total conditional **mean squared prediction error** of the frozen GP1 (GP1 estimation error + residual error + squared conditional bias) |
| Final variance | in the MLHGP family, the GP2 noise estimate enters a heteroscedastic GP together with the latent posterior uncertainty (exact IMLHGP form not verified here) | GP2 mean only; GP1 latent variance, GP1 White Noise and GP2 posterior variance are not added |
| GP1 after stage 2 | the noise model feeds a heteroscedastic GP | GP1 frozen, mean unchanged |
| Targets | noisy observations | clean power-flow states; the "noise" is model and input-measurement error |

Conceptually the experiment is closest to Hernández-Orallo's residual-based
variance enrichment of a fixed point predictor, with two differences: the
second model conditions on the full measurement vector instead of the
predicted output, and the residuals come from held-out days by design.

**Verification limits.** The full texts of the two papers could not be
retrieved from this environment (network policy; direct fetches were not
permitted). The bibliographic data and the quoted phrases come from
search-engine excerpts of the abstracts and repository records (IEEE Xplore,
PolyU institutional repository, ACM Digital Library, arXiv) and of later
papers that restate the algorithms; details beyond them (the exact form of the Bayesian residual and the
correction factor, whether IMLHGP transforms the GP2 targets, the exact
IMLHGP predictive variance, which residual set Hernández-Orallo's experiments
used) are not claimed here.
