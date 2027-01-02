"""Check one Predictable Professor run on a sine table against the answer known by construction.

Reads only the source CSV and the run's profile.json and predictions.csv, and
recomputes everything itself: row accounting, the headline from the predictions,
and the skill of the true curve sin(x) on the same holdout rows (the oracle).
"""
import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

TOL = 1e-9


def check(data_path, run_dir):
    """Return a dict of findings; raise AssertionError on a failed reconciliation."""
    src = pd.read_csv(data_path)
    doc = json.loads((run_dir / "profile.json").read_text())
    pred = pd.read_csv(run_dir / "predictions.csv")
    rows = {r["item"]: r["count"] for r in doc["rows"]}

    # 1. Rows: loaded = source rows = drops + training + holdout.
    drops = sum(v for k, v in rows.items() if k.startswith("dropped_"))
    assert rows["loaded"] == len(src), "loaded rows differ from the source"
    assert rows["loaded"] == drops + rows["training"] + rows["holdout"], "rows do not add up"
    assert len(pred) == rows["holdout"], "predictions.csv is not one line per holdout row"

    # 2. Every y_true is the source target of that row.
    assert np.allclose(pred["y_true"], src.loc[pred["row"], "y"].to_numpy(), atol=TOL, rtol=0)

    # 3. Every source column accounted for exactly once.
    names = [c["name"] for c in doc["columns"]]
    assert sorted(names) == sorted(src.columns), "column accounting differs from the source"

    # 4. Recompute the headline. With no rows dropped, the training rows are every
    #    source row not in the holdout, and the baseline is their mean. When rows
    #    were dropped (the fast profile's row cap), the output does not say which,
    #    so the baseline is taken as reported and only the score and skill are rechecked.
    holdout = set(pred["row"])
    train_mask = ~src.index.isin(holdout)
    y = pred["y_true"].to_numpy()
    mse_model = np.mean((y - pred["y_pred"].to_numpy()) ** 2)
    h = doc["headline"]
    baseline_rechecked = drops == 0
    if baseline_rechecked:
        y_train_mean = src.loc[train_mask, "y"].mean()
        mse_base = np.mean((y - y_train_mean) ** 2)
        assert abs(mse_base - h["baseline_score"]) < TOL, "baseline score does not recompute"
    else:
        mse_base = h["baseline_score"]
    skill = 1 - mse_model / mse_base
    assert abs(mse_model - h["score"]) < TOL, "headline score does not recompute"
    assert abs(skill - h["skill"]) < TOL, "skill does not recompute"

    # 5. Not the best cross-validation score (F3).
    cv_means = [m["cv_mean"] for m in doc["models"] if m["cv_mean"] is not None]
    assert h["score"] != min(cv_means), "headline equals the best CV score"

    # 6. The oracle: the true curve, scored on the same holdout rows, same baseline.
    x = src.loc[pred["row"], "x"].to_numpy()
    mse_oracle = np.mean((y - np.sin(x)) ** 2)
    oracle_skill = 1 - mse_oracle / mse_base

    # 7. Each family's best CV skill, approximated against the training variance.
    var_train = src.loc[train_mask, "y"].var(ddof=0)
    families = {}
    for m in doc["models"]:
        if m["cv_mean"] is None:
            continue
        approx = 1 - m["cv_mean"] / var_train
        families[m["family"]] = max(families.get(m["family"], -np.inf), approx)

    return {
        "run": run_dir.name,
        "profile": doc["meta"]["profile"],
        "chosen": h["model"],
        "skill": round(h["skill"], 4),
        "skill_interval": [round(h["skill_low"], 4), round(h["skill_high"], 4)],
        "p_value": h["p_value"],
        "oracle_skill_same_rows": round(oracle_skill, 4),
        "gap_to_oracle": round(oracle_skill - h["skill"], 4),
        "rests_on": [r["column"] for r in h["rests_on"]],
        "best_cv_skill_by_family_approx": {k: round(v, 4) for k, v in families.items()},
        "warnings": [w["code"] for w in doc["warnings"]],
        "rows_dropped": drops,
        "baseline_rechecked_from_source": baseline_rechecked,
        "reconciled": True,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--run", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(check(args.data, args.run), indent=2))


if __name__ == "__main__":
    main()
