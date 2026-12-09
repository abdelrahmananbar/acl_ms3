"""Offline, run once: reproduce the Milestone 1 final podium model and save it with its preprocessing.

The MS1 notebook (Deliverables/MS1.ipynb) chose the model but never wrote it to disk. This script repeats
exactly the notebook steps that the final model depends on, then checks the result against the numbers the
notebook printed before saving anything:

  Part A §2.5.2  grid 0 -> pit-lane start / did not start; on_grid = the cars that line up
  Part A §2.5.6  front-row grid slots corrected from the race reports
  Part A §2.5.7  one row per (raceId, driverId): the car the driver started
  Part C §2, §4  cars on the grid, Indianapolis 500 excluded; grid_eff, pit_lane, form features (past races only)
  Part C §5, §6  MICE fill (fitted on training rows only); features grid + form
  Part C §8, §9  logistic regression C=0.1; threshold = best F1 on the walk-forward windows 2014-2019
  Part C §11     SHAP (permutation, 200-row background) and LIME on the unscaled training matrix

Outputs (Milestone3/artifacts/):
  podium_model.joblib      imputer + scaler/logistic pipeline + threshold + feature names + MS1 metrics
  explainer_data.npz       SHAP background rows and the LIME training matrix (same as MS1)
  global_importance.json   MS1 global SHAP (mean |SHAP|) and permutation importance, for the explanation prompt
  feature_table.csv    the pre-race features of every car on the grid 1950-2024 + actual finish
  feature_ranges.json      observed range of each feature (for the manual-input validation)

Usage:  python build_model_artifacts.py            (reads ../../Data)
"""
import json
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
from sklearn.experimental import enable_iterative_imputer  # noqa: F401
from sklearn.impute import IterativeImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score as ap, f1_score, precision_recall_curve, precision_score, recall_score, roc_auc_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from podium_model import FEATURES, FLAG_FEATURES, design_matrix, feature_names  # noqa: E402

warnings.filterwarnings("ignore")
DATA = HERE.parent.parent / "Data"
OUT = HERE.parent / "artifacts"

# the numbers MS1 printed (Part C §9 and §12); the reproduction must match them
MS1 = {"threshold": 0.334, "val_pr_auc": 0.711, "test_pr_auc": 0.709, "test_roc_auc": 0.934, "test_f1": 0.665, "norris_pole_2024": 0.597}
TOL = 0.0015


def read(name):
    return pd.read_csv(DATA / f"{name}.csv", na_values=["\\N"])


# ------------------------------------------------------------------ Part A: driver_race (one row per driver per race)

def build_driver_race(results, status, races):
    r = results.copy()
    status_name = status.set_index("statusId")["status"]
    # §2.5.2 what grid = 0 means
    dnq = r["statusId"].map(status_name).isin({"Did not qualify", "Did not prequalify", "107% Rule"})
    withdrew = r["positionText"].eq("W") & r["laps"].eq(0)
    r["started"] = ~dnq & ~withdrew & ((r["grid"] > 0) | (r["laps"] > 0))
    r["pit_lane_start"] = r["started"] & (r["grid"] == 0)
    r["on_grid"] = (~dnq & (r["grid"] > 0)) | r["pit_lane_start"]
    # §2.5.6 front-row slots corrected from the race reports: (raceId, car number) -> grid
    fixes = {(824, 32): 9, (824, 28): 22, (717, 2): 6}
    fix = pd.Series([fixes.get((a, b)) for a, b in zip(r["raceId"], r["number"])], index=r.index, dtype=float)
    r.loc[fix.notna(), "grid"] = fix[fix.notna()]
    # §2.5.7 shared drives: keep the car the driver started
    grain = ["raceId", "driverId"]
    r["shared_car"] = r.duplicated(["raceId", "positionOrder"], keep=False)
    first_in_car = r["resultId"].eq(r.groupby(["raceId", "number"], dropna=False)["resultId"].transform("min")) | r["number"].isna()
    dup_mask = r.duplicated(grain, keep=False)
    dup = r[dup_mask].assign(first_in_car=first_in_car[dup_mask])
    own = dup.sort_values(grain + ["first_in_car", "shared_car", "positionOrder", "resultId"],
                          ascending=[True, True, False, True, True, True]).drop_duplicates(grain)
    dr = pd.concat([r[~dup_mask], own.drop(columns="first_in_car")]).sort_values(["raceId", "positionOrder"]).reset_index(drop=True)
    assert not dr.duplicated(grain).any()
    return dr


# ------------------------------------------------------------------ Part C: modelling table with the pre-race features

def build_table(dr, races):
    races = races.assign(date=pd.to_datetime(races["date"]))
    indy = set(races.loc[races["name"].eq("Indianapolis 500"), "raceId"])
    r = (dr.loc[dr["on_grid"] & ~dr["raceId"].isin(indy), ["resultId", "raceId", "driverId", "constructorId", "grid", "positionOrder", "pit_lane_start"]]
           .astype({"grid": float, "pit_lane_start": bool})
           .merge(races[["raceId", "year", "round", "date", "name", "circuitId"]], on="raceId", how="left", validate="many_to_one"))
    r["field"] = r.groupby("raceId")["driverId"].transform("size")
    r["pit_lane"] = r["pit_lane_start"].astype(float)
    r["grid_eff"] = np.where(r["grid"] > 0, r["grid"], r["field"] + 1).astype(float)
    r["podium"] = (r["positionOrder"] <= 3).astype(int)
    r = r.sort_values(["date", "raceId", "driverId"]).reset_index(drop=True)
    r["t"] = r.groupby("date").ngroup()
    g = r.groupby("driverId")
    r["prev_races"] = g.cumcount()
    r["log_prior_starts"] = np.log1p(r["prev_races"])
    # driver form: share of podiums in the previous 20 races (shift(1): this race never included)
    r["drv_pod_20"] = g["podium"].transform(lambda s: s.shift(1).rolling(20, min_periods=1).mean())
    # team form: by constructor ID, a new history after a gap of more than one season (a "stint")
    cy = r[["constructorId", "year"]].drop_duplicates().sort_values(["constructorId", "year"])
    cy["stint"] = cy.groupby("constructorId")["year"].diff().fillna(0).gt(1).astype(int).groupby(cy["constructorId"]).cumsum()
    r = r.merge(cy, on=["constructorId", "year"])
    r["cid"] = r["constructorId"].astype(str) + "_" + r["stint"].astype(str)
    tw = r.groupby(["cid", "t"]).agg(pod=("podium", "sum"), n=("podium", "size")).reset_index().sort_values(["cid", "t"])
    gw = tw.groupby("cid")
    tw["team_pod_3"] = gw["pod"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum()) / gw["n"].transform(lambda s: s.shift(1).rolling(3, min_periods=1).sum())
    r = r.merge(tw[["cid", "t", "team_pod_3"]], on=["cid", "t"], how="left")
    return r.sort_values(["t", "raceId", "driverId"]).reset_index(drop=True)


# ------------------------------------------------------------------ Part C: fill, model, threshold

def fit_imputer(D):
    X = D[FEATURES].astype(float)
    lo, hi = X.min().to_numpy(), X.max().to_numpy()
    hi = np.where(hi > lo, hi, lo + 1e-6)
    return IterativeImputer(max_iter=10, random_state=0, min_value=lo, max_value=hi).fit(X)


def fit(D):
    imp = fit_imputer(D)
    Z = design_matrix(imp, D)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=0.1, max_iter=5000)).fit(Z, D["podium"].to_numpy())
    return imp, model, Z


def best_thr(y, p):
    pr, rc, th = precision_recall_curve(y, p)
    f1 = 2 * pr * rc / np.clip(pr + rc, 1e-9, None)
    return float(th[np.nanargmax(f1[:-1])])


def check(name, got, want):
    ok = abs(got - want) <= TOL
    print(f"  {name:<28} reproduced {got:.4f} | MS1 {want:.3f} | {'OK' if ok else 'MISMATCH'}")
    return ok


def main():
    T = {n: read(n) for n in ["results", "races", "status", "drivers"]}
    dr = build_driver_race(T["results"], T["status"], T["races"])
    assert len(dr) == 26668, f"MS1 Part A has 26,668 driver-race rows, got {len(dr)}"
    r = build_table(dr, T["races"])
    assert len(r) == 24705, f"MS1 Part C has 24,705 cars on the grid, got {len(r)}"
    yr, y = r["year"].to_numpy(), r["podium"].to_numpy()
    print(f"modelling table: {len(r):,} cars on the grid, {yr.min()}-{yr.max()}")

    # the threshold: walk-forward windows 2014-2019 (train from 1950 up to `last`, score the next two seasons)
    ys, ps = [], []
    for last, a, b in [(2013, 2014, 2015), (2015, 2016, 2017), (2017, 2018, 2019)]:
        imp, model, _ = fit(r[yr <= last])
        ev = (yr >= a) & (yr <= b)
        ps.append(model.predict_proba(design_matrix(imp, r[ev]))[:, 1]); ys.append(y[ev])
    thr = best_thr(np.concatenate(ys), np.concatenate(ps))

    # validation: train 1950-2019, score 2020-21
    imp_v, model_v, _ = fit(r[yr <= 2019])
    val = (yr >= 2020) & (yr <= 2021)
    p_val = model_v.predict_proba(design_matrix(imp_v, r[val]))[:, 1]

    # the final model: train 1950-2021 (MS1 §11 "refitted once on 1950-2021 and kept"), test 2022-24
    imputer, model, Ztr = fit(r[yr <= 2021])
    test = yr >= 2022
    Zt = design_matrix(imputer, r[test]); p_t = model.predict_proba(Zt)[:, 1]; y_t = y[test]
    last_race = r.loc[test, "raceId"].max()
    pole = r[(r["raceId"] == last_race) & (r["grid_eff"] == 1)].iloc[0]
    p_pole = model.predict_proba(design_matrix(imputer, pole.to_frame().T))[0, 1]

    metrics = {"threshold": thr, "val_pr_auc": ap(y[val], p_val), "test_pr_auc": ap(y_t, p_t), "test_roc_auc": roc_auc_score(y_t, p_t),
               "test_f1": f1_score(y_t, (p_t >= thr).astype(int)), "norris_pole_2024": p_pole}
    print("checks against the MS1 notebook:")
    ok = all([check(k, metrics[k], MS1[k]) for k in MS1])
    if not ok:
        sys.exit("The reproduction does not match MS1: nothing saved.")
    metrics |= {"test_precision": precision_score(y_t, (p_t >= thr).astype(int)), "test_recall": recall_score(y_t, (p_t >= thr).astype(int))}

    # explainers, as in MS1 §11
    import shap
    names = feature_names()
    predict = lambda Z: model.predict_proba(np.asarray(Z, dtype=float))[:, 1]
    bg = shap.sample(Ztr, 200, random_state=0)
    # seed: a rebuild gives the same global SHAP (the committed global_importance.json predates the seed; a seeded rebuild
    # differs in the 4th decimal, e.g. team form 0.0245 vs 0.0244, so the file is kept as evaluated)
    explainer = shap.Explainer(predict, shap.maskers.Independent(bg), feature_names=names, algorithm="permutation", seed=0)
    idx = np.random.default_rng(0).choice(len(Zt), size=min(400, len(Zt)), replace=False)
    sv = explainer(Zt[idx], max_evals=2 * Zt.shape[1] + 1, silent=True)
    mean_abs = dict(zip(names, np.abs(sv.values).mean(axis=0).round(4).tolist()))
    base = ap(y_t, p_t); rng = np.random.default_rng(0); perm = {}
    for j, nm in enumerate(FEATURES):
        drops = []
        for _ in range(5):
            Zp = Zt.copy(); Zp[:, j] = rng.permutation(Zp[:, j]); drops.append(base - ap(y_t, predict(Zp)))
        perm[nm] = round(float(np.mean(drops)), 4)

    OUT.mkdir(parents=True, exist_ok=True)
    joblib.dump({"imputer": imputer, "model": model, "threshold": thr, "features": FEATURES, "flag_features": FLAG_FEATURES,
                 "feature_names": names, "trained_on": "1950-2021 (cars on the grid, Indianapolis 500 excluded)",
                 "model_name": "logistic regression (C=0.1, z-score scaling, MICE fill)", "ms1_metrics": metrics,
                 "sklearn_version": sklearn.__version__}, OUT / "podium_model.joblib")
    np.savez_compressed(OUT / "explainer_data.npz", shap_background=bg, lime_training=Ztr, feature_names=np.array(names))
    (OUT / "global_importance.json").write_text(json.dumps({
        "source": "MS1 final model, test seasons 2022-2024 (400 sampled cars for SHAP)",
        "mean_abs_shap": dict(sorted(mean_abs.items(), key=lambda kv: -kv[1])),
        "permutation_pr_auc_drop": dict(sorted(perm.items(), key=lambda kv: -kv[1])),
        "base_value": float(np.mean(sv.base_values))}, indent=2), encoding="utf-8")
    cols = ["raceId", "driverId", "constructorId", "year", "round", "date", "name", "circuitId", "grid", "grid_eff", "pit_lane",
            "drv_pod_20", "team_pod_3", "log_prior_starts", "prev_races", "positionOrder", "podium"]
    r[cols].to_csv(OUT / "feature_table.csv", index=False)
    # valid form inputs = every value a real car had in the data (1950-2024), not only the training seasons: with
    # 1950-2021 alone the experience cap was 350 starts, and Alonso (2022-24, up to 403) or Hamilton (late 2024) were
    # refused by the form (the model itself accepts any value; nothing is refit)
    ranges = {f: {"min": float(r[f].min()), "max": float(r[f].max())} for f in FEATURES}
    ranges["grid_eff"]["max_field"] = int(r["field"].max())
    ranges["prev_races"] = {"min": 0, "max": int(r["prev_races"].max())}
    (OUT / "feature_ranges.json").write_text(json.dumps(ranges, indent=2), encoding="utf-8")
    print(f"saved to {OUT}: podium_model.joblib, explainer_data.npz, global_importance.json, feature_table.csv, feature_ranges.json")
    print("global SHAP (mean |SHAP|):", mean_abs)
    print("permutation importance (PR-AUC drop):", perm)


if __name__ == "__main__":
    main()
