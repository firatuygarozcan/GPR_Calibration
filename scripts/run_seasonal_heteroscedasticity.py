"""Four-season heteroscedasticity experiment (|V|), corrected protocol.

Phases (run in this order; each later phase checks the earlier ones):

  penalty-study   synthetic study of penalty-selection rules (no real data)
  develop         development phase for one or all seasons (training + variance-model days only)
  freeze          write the four-season freeze record (after committing the development results)
  evaluate        final test evaluation (refuses to run unless the freeze is committed unchanged)
  present         figures, dashboard and report tables from the evaluation results
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

SEASONS = ("winter", "spring", "summer", "autumn")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("penalty-study", "develop", "freeze", "evaluate", "present"))
    parser.add_argument("--season", choices=SEASONS + ("all",), default="all")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    seasons = SEASONS if args.season == "all" else (args.season,)

    if args.phase == "penalty-study":
        from gpr_calibration.heteroscedastic.seasonal import paths, penalty_study
        out = paths.protocol_directory()
        out.mkdir(parents=True, exist_ok=True)
        raw, summary, paired = penalty_study.run_study(workers=args.workers)
        raw.to_csv(out / "penalty_rule_simulation_replicates.csv", index=False)
        summary.to_csv(out / "penalty_rule_simulation_summary.csv", index=False)
        paired.to_csv(out / "penalty_rule_simulation_paired.csv", index=False)
        print(summary.to_string())
        return 0
    if args.phase == "develop":
        from gpr_calibration.heteroscedastic.seasonal import development
        for season in seasons:
            development.run(season, workers=args.workers)
        return 0
    if args.phase == "freeze":
        from gpr_calibration.heteroscedastic.seasonal import freeze
        freeze.write_freeze_record()
        return 0
    if args.phase == "evaluate":
        from gpr_calibration.heteroscedastic.seasonal import evaluation_phase
        evaluation_phase.run(seasons)
        return 0
    if args.phase == "present":
        from gpr_calibration.heteroscedastic.seasonal import presentation
        presentation.run()
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
