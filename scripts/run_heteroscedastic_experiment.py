"""Run the winter heteroscedasticity experiment (|V|, input-dependent residual variance).

    python scripts/run_heteroscedastic_experiment.py                     # winter, GPs refitted
    python scripts/run_heteroscedastic_experiment.py --reuse-checkpoints # reuse GP checkpoints on identical rows
    python scripts/run_heteroscedastic_experiment.py --no-presentation   # skip figures, dashboard, REPORT.md

Results: ``results/heteroscedastic/<season>/`` (see its REPORT.md and dashboard.html).
The original calibration pilot and its results are not touched.
"""

from __future__ import annotations

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpr_calibration.heteroscedastic import pipeline  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", default="winter", choices=["winter"],
                        help="season (the experiment is specified for winter only)")
    parser.add_argument("--reuse-checkpoints", action="store_true",
                        help="reuse saved GP checkpoints trained on identical rows instead of refitting")
    parser.add_argument("--no-presentation", action="store_true",
                        help="skip figures, dashboard and the generated REPORT.md")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)
    warnings.filterwarnings("ignore", category=FutureWarning)
    pipeline.run(args.season, reuse_checkpoints=args.reuse_checkpoints, verbose=not args.quiet,
                 presentation=not args.no_presentation)
    return 0


if __name__ == "__main__":
    sys.exit(main())
