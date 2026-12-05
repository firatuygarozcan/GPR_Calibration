"""Development-only audit of the original winter selection (docs/heteroscedasticity_protocol_deviation.md §4).

Re-runs the *original* selection code (``gpr_calibration.heteroscedastic.selection``, its own one-SE
rules) on the five winter variance-model days with alternative grids (G0-G4), and the penalty path of the
originally selected class. The inputs are the winter development artifacts of the corrected experiment
(``results/heteroscedastic_seasonal/winter/development``), which contain no test day; nothing of the
original experiment's test data is read. Output:
``results/heteroscedastic_seasonal/protocol/winter_deviation_audit.json``.
"""

import itertools
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from gpr_calibration.heteroscedastic import selection as sel  # noqa: E402
from gpr_calibration.heteroscedastic import variance_model as vm  # noqa: E402
from gpr_calibration.heteroscedastic.seasonal import isolation, paths  # noqa: E402
from gpr_calibration.provenance import write_json  # noqa: E402

ALL6 = ("p_sum", "q_sum", "v_mean", "v_spread", "p_min", "log_v_lat")


def subsets(features):
    return tuple(c for r in range(1, len(features) + 1) for c in itertools.combinations(features, r))


def load_development(season="winter"):
    directory = paths.development_directory(season)
    pred = pd.read_parquet(directory / "variance_model_day_predictions.parquet")
    feats = pd.read_parquet(directory / "variance_model_day_features.parquet")
    expected = isolation.development_split(season)["variance_model_days"]
    if sorted(pred["day_of_year"].unique()) != sorted(expected):
        raise RuntimeError("Audit input is not exactly the variance-model days.")
    wide = {c: pred.pivot(index="simbench_step", columns="bus", values=c) for c in ("y_true", "mean", "v_lat", "w0")}
    feats = feats.set_index("simbench_step").loc[wide["mean"].index]
    days = feats["day_of_year"].to_numpy(int)
    operating = feats[["p_sum", "q_sum", "v_mean", "v_spread", "p_min"]].reset_index(drop=True)
    e = (wide["y_true"] - wide["mean"]).to_numpy(float)
    return e, wide["v_lat"].to_numpy(float), wide["w0"].iloc[0].to_numpy(float), operating, days


def main():
    e, v_lat, w0, operating, days = load_development()
    original = dict(FEATURE_SETS=sel.FEATURE_SETS, SHARED_LAMS=sel.SHARED_LAMS, PARTIAL_LAMS=sel.PARTIAL_LAMS,
                    INDEPENDENT_LAMS=sel.INDEPENDENT_LAMS)
    wide = dict(SHARED_LAMS=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0), PARTIAL_LAMS=((1e-3, 1e-1), (1e-3, 1e-2, 1e-1, 1.0)),
                INDEPENDENT_LAMS=(1e-5, 1e-4, 1e-3, 1e-2, 1e-1, 1.0))
    grids = {
        "G0 original grid (10 hand-chosen sets)": {},
        "G1 the 6 single features": dict(FEATURE_SETS=tuple((f,) for f in ALL6)),
        "G2 all 31 subsets of the 5 operating features": dict(FEATURE_SETS=subsets(ALL6[:5])),
        "G3 all 63 subsets of the 6 features": dict(FEATURE_SETS=subsets(ALL6)),
        "G4 = G3 with slope grids widened to 1e-5..1": dict(FEATURE_SETS=subsets(ALL6), **wide),
    }
    _, _, _, a_choice = sel.stage_a(e, v_lat, w0, operating, days)
    rows = []
    try:
        for name, patch in grids.items():
            for key, value in {**original, **patch}.items():
                setattr(sel, key, value)
            start = time.time()
            table, _, _, choice = sel.stage_b(e, v_lat, w0, operating, days, a_choice["selected_lam_int"])
            rows.append({"grid": name, "n_specs": int(len(table)), "cv_best_D1": choice["best_label"],
                         "selected_B": choice["selected_label"], "n_within_one_se": choice["n_within_one_se"],
                         "best_cv_nlpd": float(table["cv_nlpd"].min()), "seconds": round(time.time() - start, 1)})
            print(json.dumps(rows[-1]), flush=True)
    finally:
        for key, value in original.items():
            setattr(sel, key, value)
    path_rows = []
    Z = vm.feature_tensor(("v_mean",), operating, v_lat)
    for lam in (1e-3, 1e-2, 1e-1, 1.0, 10.0):
        spec = vm.VarianceSpec(("v_mean",), "shared", math.inf, lam_shared=lam)
        model = vm.ResidualVarianceModel(spec).fit(e, v_lat, w0, Z)
        cv = vm.cross_validate(spec, e, v_lat, w0, Z, days)
        path_rows.append({"lam_shared": lam, "gamma": float(np.ravel(model.gamma)[0]),
                          "cv_nlpd": float(cv["nlpd"].mean())})
        print(json.dumps(path_rows[-1]), flush=True)
    out = paths.protocol_directory() / "winter_deviation_audit.json"
    write_json(out, {"source": "winter development artifacts of the corrected experiment (variance-model days only)",
                     "stage_a_selected_lam_int": "inf" if math.isinf(a_choice["selected_lam_int"])
                     else a_choice["selected_lam_int"],
                     "grids": rows, "penalty_path_shared_v_mean_anchored": path_rows})
    print(f"-> {out}")


if __name__ == "__main__":
    main()
