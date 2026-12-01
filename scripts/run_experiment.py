"""Run the calibration experiment for one or more seasons.

    python scripts/run_experiment.py                      # config.ENABLED_SEASONS (winter)
    python scripts/run_experiment.py --season winter --reference-results ../PhI-GPR/results

``--reference-results`` points to the ``results/`` folder of a read-only
PhI-GPR checkout at the reference commit; it enables the reproduction check.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpr_calibration import pipeline  # noqa: E402
from gpr_calibration.config import ENABLED_SEASONS, SEASON_ORDER  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--season", action="append", choices=SEASON_ORDER,
                        help="season to run (repeatable); default: config.ENABLED_SEASONS")
    parser.add_argument("--reference-results", default=None,
                        help="PhI-GPR results/ folder (read only) for the reproduction check")
    parser.add_argument("--reuse-checkpoints", action="store_true",
                        help="reuse saved GP checkpoints trained on identical rows instead of refitting")
    args = parser.parse_args(argv)
    pipeline.REUSE_CHECKPOINTS = bool(args.reuse_checkpoints)
    for season in args.season or ENABLED_SEASONS:
        pipeline.run_season(season, reference_results=args.reference_results)
    return 0


if __name__ == "__main__":
    sys.exit(main())
