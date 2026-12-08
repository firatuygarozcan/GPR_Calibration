"""Post-hoc Student-t predictive distribution on the frozen 15-day GPR (see results/student_t_posthoc/PROTOCOL.md).

Stages (run in this order):
  calibration  verify the reused Model B artifacts, fit c and (nu, k) on the 15 calibration days,
               leave-one-day-out cross-validation, write frozen_parameters.json
  test         evaluate G, G_c and T on the 61 test days, figures and report
  report       rebuild figures and report from the exported files
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpr_calibration.student_t.pipeline import rebuild_presentation, run_calibration, run_test  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("calibration", "test", "report"), required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.stage == "calibration":
        run_calibration()
    elif args.stage == "test":
        run_test()
    else:
        print(rebuild_presentation())


if __name__ == "__main__":
    main()
