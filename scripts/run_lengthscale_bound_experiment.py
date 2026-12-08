"""Model B's 15-day GPR with the RBF length scale bounded above by 18 (see results/lengthscale_upper_bound_18/PROTOCOL.md).

Stages (run in this order):
  train     verify the reused Model B, fit L18, training diagnostics, frozen record
  evaluate  evaluate B and L18 on the 15 calibration days and the 61 test days, figures and report
  report    rebuild figures and report from the exported files
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpr_calibration.lengthscale_bound import pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("train", "evaluate", "report"), required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.stage == "train":
        pipeline.run_train()
    elif args.stage == "evaluate":
        pipeline.run_evaluate()
    else:
        print(pipeline.rebuild_presentation())


if __name__ == "__main__":
    main()
