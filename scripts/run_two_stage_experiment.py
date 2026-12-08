"""Run the two-stage residual-GP experiment (winter, |V|).

    python scripts/run_two_stage_experiment.py --stage development   # fits, diagnostics, frozen record
    python scripts/run_two_stage_experiment.py --stage test          # loads the frozen models, scores test days
    python scripts/run_two_stage_experiment.py --stage report        # figures and report from saved results

The test stage refuses to run without the frozen record of the development
stage and checks every checkpoint hash and the protocol hash against it.
Protocol: results/two_stage_residual_gp/PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpr_calibration.two_stage import pipeline  # noqa: E402
from gpr_calibration.two_stage.config import SEASON  # noqa: E402


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stage", choices=("development", "test", "report"), required=True)
    parser.add_argument("--season", default=SEASON, choices=(SEASON,))
    args = parser.parse_args(argv)
    if args.stage == "development":
        pipeline.run_development(args.season)
    elif args.stage == "test":
        pipeline.run_test(args.season)
    else:
        pipeline.rebuild_presentation(args.season)


if __name__ == "__main__":
    main()
