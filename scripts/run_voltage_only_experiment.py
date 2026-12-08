"""Voltage-only GPR and normalization ablation (see results/voltage_only_normalization/PROTOCOL.md).

Stages (run in this order):
  diagnostics  training-only preprocessing diagnostics (feature SDs, noise, SNR, pairwise distances, scales)
  train        verify and import Model A, fit B, C, D, E, training diagnostics and checks, frozen record
  local-restarts  supplementary per-output-stage restarts around the fitted optima (report, deviation 1)
  evaluate     evaluate A-E on the 15 calibration days (primary) and the 61 test days (exploratory)
  report       rebuild figures and report from the exported files
"""

import argparse
import sys
import warnings
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from gpr_calibration.voltage_only import pipeline  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stage", choices=("diagnostics", "train", "local-restarts", "evaluate", "report"),
                        required=True)
    args = parser.parse_args()
    warnings.filterwarnings("ignore", category=FutureWarning)
    if args.stage == "diagnostics":
        pipeline.run_diagnostics()
    elif args.stage == "train":
        pipeline.run_train()
    elif args.stage == "local-restarts":
        pipeline.run_local_restarts()
    elif args.stage == "evaluate":
        pipeline.run_evaluate()
    else:
        print(pipeline.rebuild_presentation())


if __name__ == "__main__":
    main()
