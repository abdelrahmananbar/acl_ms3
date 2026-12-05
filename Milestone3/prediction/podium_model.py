"""The Milestone 1 podium model at inference time: load the saved artifacts and score one feature row.

Nothing here fits anything. The artifacts are produced once, offline, by build_model_artifacts.py,
which reproduces the MS1 notebook's final model (Part C §9-12) and checks it against the notebook's numbers.
"""
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

ARTIFACTS = Path(__file__).resolve().parent.parent / "artifacts"
MODEL_FILE = ARTIFACTS / "podium_model.joblib"

# MS1 final feature set (§6e: grid + form), in the order the model was trained on
FEATURES = ["grid_eff", "pit_lane", "drv_pod_20", "team_pod_3", "log_prior_starts"]
# features that can be empty (debutant driver / new team); each gets a 0/1 "(filled)" flag, as in MS1's Design class
FLAG_FEATURES = ["drv_pod_20", "team_pod_3"]


def design_matrix(imputer, D):
    """MS1 Design.transform for the MICE variant: impute the features, append one 0/1 flag per fillable feature."""
    X = D[FEATURES].astype(float)
    flags = X[FLAG_FEATURES].isna().astype(float).to_numpy()
    filled = imputer.transform(X)
    return np.c_[filled, flags]


def feature_names():
    return FEATURES + [f + " (filled)" for f in FLAG_FEATURES]


def load_artifacts(path=MODEL_FILE):
    art = joblib.load(path)
    # saved with scikit-learn 1.6.1; from 1.7 SimpleImputer also keeps _fill_dtype (= its fit dtype). Nothing is refit.
    init = art["imputer"].initial_imputer_
    if not hasattr(init, "_fill_dtype"):
        init._fill_dtype = init._fit_dtype
    return art


def predict_matrix(art, Z):
    """P(podium) for already-designed rows (used by the SHAP / LIME explainers)."""
    return art["model"].predict_proba(np.asarray(Z, dtype=float))[:, 1]


def predict_record(art, record):
    """record: {feature: value}; a missing driver/team form may be left out (it is filled by MICE, as in MS1)."""
    D = pd.DataFrame([{f: record.get(f, np.nan) for f in FEATURES}], dtype=float)
    Z = design_matrix(art["imputer"], D)
    p = float(predict_matrix(art, Z)[0])
    return {"probability": p,
            "prediction": "podium" if p >= art["threshold"] else "no podium",
            "threshold": art["threshold"],
            "filled": [f for f in FLAG_FEATURES if pd.isna(D.at[0, f])],
            "design_row": Z[0]}
