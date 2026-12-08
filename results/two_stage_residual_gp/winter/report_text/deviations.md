No change was made to the method, the split, the models, the safeguard or the evaluation plan after the protocol was committed (`PROTOCOL.md`, commit `96fe5d0`, SHA-256 recorded in `frozen_record.json` and verified by the test stage). The development observations were written down before the test stage (`development/DEVELOPMENT_NOTE.md`). They anticipated the floor problem, and the protocol was deliberately left unchanged (see the decision there).

Procedural points, stated for completeness:

1. **Code state of the development run.**
   - The development stage ran from the experiment code before it was committed. The new package files were still untracked at commit `96fe5d0`.
   - `frozen_record.json` therefore records commit `96fe5d0` with `git_dirty = false`, because the dirty check ignores untracked files.
   - The code and the frozen development outputs were committed together in `4a42da6`, before the test stage ran.
   - The development outputs (checkpoints) are protected by the SHA-256 hashes in the frozen record. The test stage and `tests/test_two_stage.py` verify those hashes.
2. **Code fixes before the test stage** (test-stage and evaluation code only; none touches the development code path or a fitted model):
   - the matched-pair window search was corrected at floating-point boundaries, an error found by the brute-force unit test;
   - a broken line was removed from `run_test`.
3. **Fixes after the test stage** (presentation only; no prediction or metric was recomputed):
   - **Report crash.** Report generation first failed on an integer format applied to float values (`report._fmt`). It was fixed, and the report was rebuilt from the exported files with `--stage report`.
   - **Manifest.** `rebuild_presentation` now refreshes the file list in `manifest.json`.
   - **Figures.** The log-axis ticks of two figures were changed so that labels no longer overlap.
4. **Erratum in the development note.** Point 2 of `DEVELOPMENT_NOTE.md` says GP2's length scale acts on "~39 standardized input dimensions". The correct number is **35** non-constant inputs; the 43 input columns include 8 constant known-zero columns. The note is left unchanged as a pre-test record. The error has no consequence.
5. **Validation table (§5).** The "pass" entries are written by the report generator. Each corresponds to a check that raises an exception in the pipeline, so the run would have stopped if it had failed. The values are recorded in `validation/development_checks.json` and `validation/test_checks.json`. The hash checks run when the frozen record is loaded, and again in the results tests.
6. **Additional descriptive numbers.** §8 adds descriptive breakdowns that are not in the pre-registered plan, all computed from the exported test arrays:
   - 95 % coverage with floored predictions excluded;
   - the share of C's variances below B's;
   - the floor rate per bus;
   - the comparison of within-bus Spearman correlations bus by bus.

   They serve only to explain the pre-registered results and were not used for any decision.
