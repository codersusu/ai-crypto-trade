"""Second implementation. Expanding time checks, sklearn/SVD and prefix invariance."""

import warnings
import pandas as pd
import numpy as np
from sklearn.linear_model import Ridge
from sklearn.preprocessing import StandardScaler
from common import T, csv, NY
from ridge import load, walk
from features import F, M2


def independent(features, labels, model, month):
    # Rebuild time cuts from the event timestamps and calendar dates alone.
    now = pd.Timestamp(month + "-01", tz=NY)
    start = (now.tz_localize(None) - pd.Timedelta(days=730)).tz_localize(NY)
    feature_names = M2 if model == "M2" else F
    target = "net_bp_4" if model == "M2" else "inc_bp"
    exit_stamp = "exit_ms_4" if model == "M2" else "exit_ms_8"
    end = pd.to_datetime(labels[exit_stamp], unit="ms", utc=True)
    time = pd.to_datetime(features.decision_ms, unit="ms", utc=True)
    selected = (time >= start) & (time < now) & (end < now) & labels[target].notna()
    predict = (time >= now) & (time < now + pd.DateOffset(months=1))
    x = features[feature_names].copy()
    a = x.loc[selected]
    b = x.loc[predict]
    if model == "M2":
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            sc = StandardScaler().fit(a)
            X = np.nan_to_num(sc.transform(a)).clip(-3, 3)
            test = np.nan_to_num(sc.transform(b)).clip(-3, 3)
        alpha = 50
    else:

        def add(d):
            return np.c_[d.fillna(a.median()).fillna(0.0), d.isna().astype(float)]

        sc = StandardScaler().fit(add(a))
        X = sc.transform(add(a)).clip(-4, 4)
        test = sc.transform(add(b)).clip(-4, 4)
        alpha = int(selected.sum())
    y = labels.loc[selected, target].clip(-500, 500)
    fit = Ridge(alpha=alpha, fit_intercept=True, solver="svd").fit(X, y)
    return int(selected.sum()), features.index[predict], fit.predict(test)


def check(mode):
    rows = []
    f, g = load(mode)
    logs = pd.read_csv(T / f"windows_{mode}.csv")
    pred = pd.read_csv(T / f"predictions_{mode}.csv.gz", float_precision="round_trip")
    for record in logs.itertuples():
        name = record.model
        if not record.n_out:
            continue
        n, index, expected = independent(f, g, name, record.month)
        reference = pred.loc[index, name + "_bp"].to_numpy()
        gap = abs(expected - reference).max()
        assert gap < 1e-8 and n == record.n
        assert np.array_equal(expected > 0, reference > 0)
        rows.append(
            dict(
                data=mode,
                model=name,
                month=record.month,
                n=n,
                tests=len(index),
                max_error=gap,
                sign_changes=int(((expected > 0) != (reference > 0)).sum()),
            )
        )
    # Perturb every future label and subsequent feature vector at staggered points.
    for model in ["M2", "F"]:
        score = pred[model + "_bp"].to_numpy()
        cols = M2 if model == "M2" else F
        target = "net_bp_4" if model == "M2" else "inc_bp"
        for k in range(250, len(f), 29):
            x = f.copy()
            y = g.copy()
            x.loc[k + 1 :, cols[::-1]] = 0
            y.loc[k:, target] = np.where(y.loc[k:, target] > 0, -1e9, 1e9)
            got = walk(x, y, model, last=f.date.iloc[k][:7])[0]
            np.testing.assert_allclose(
                got[: k + 1], score[: k + 1], atol=1e-8, rtol=0, equal_nan=True
            )
    return rows


if __name__ == "__main__":
    results = pd.DataFrame(check("gaps") + check("archive"))
    csv(results, "solver.csv")
    print(
        results.groupby(["model", "data"]).agg(
            {"tests": "sum", "max_error": "max", "sign_changes": "sum"}
        )
    )
