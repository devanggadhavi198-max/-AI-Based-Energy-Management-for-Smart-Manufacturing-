"""Diebold-Mariano tests of the forecast errors behind hypotheses H1 and H2 (test partition, saved predictions only)."""
import numpy as np
import pandas as pd
from math import erf, sqrt

from src import config as C

# (hypothesis, model A, model B): H0 equal accuracy; a negative statistic means A is more accurate than B
PAIRS = [
    ("H1", "RandomForest", "Persistence"), ("H1", "XGBoost", "Persistence"),
    ("H1", "RandomForest", "LinearRegression"), ("H1", "XGBoost", "LinearRegression"),
    ("H2", "LSTM", "RandomForest"), ("H2", "LSTM", "XGBoost"),
    ("H2", "BiLSTM", "RandomForest"), ("H2", "BiLSTM", "XGBoost"),
    ("RF vs XGB", "RandomForest", "XGBoost"),
]
LOSSES = {"absolute": np.abs, "squared": np.square}


def newey_west_var(d, lag):
    """Long-run variance of a series with Bartlett weights."""
    d = d - d.mean()
    n = len(d)
    v = d @ d / n
    for k in range(1, lag + 1):
        v += 2 * (1 - k / (lag + 1)) * (d[k:] @ d[:-k]) / n
    return v


def dm_test(e_a, e_b, loss, lag=C.DM_HAC_LAG):
    """Diebold-Mariano statistic and two-sided p-value for the loss differential L(e_a) - L(e_b)."""
    d = LOSSES[loss](np.asarray(e_a, float)) - LOSSES[loss](np.asarray(e_b, float))
    var = newey_west_var(d, lag)
    stat = d.mean() / sqrt(var / len(d)) if var > 0 else 0.0
    p = 2 * (1 - 0.5 * (1 + erf(abs(stat) / sqrt(2))))
    return float(d.mean()), float(stat), float(p)


def errors(model):
    p = pd.read_csv(C.PREDICTIONS / f"{model}.csv", parse_dates=["target_time"]).set_index("target_time")
    return p["y_true"] - p["y_pred"]


def table():
    rows = []
    for hyp, a, b in PAIRS:
        ea, eb = errors(a), errors(b)
        assert ea.index.equals(eb.index), "predictions must cover the same intervals"
        for loss in LOSSES:
            mean_d, stat, p = dm_test(ea.to_numpy(), eb.to_numpy(), loss)
            rows.append({"hypothesis": hyp, "model_a": a, "model_b": b, "loss": loss, "n": len(ea),
                         "mean_loss_difference": mean_d, "dm_statistic": stat, "p_value": p,
                         "significant": p < C.DM_ALPHA, "more_accurate": a if stat < 0 else b})
    return pd.DataFrame(rows)


def main():
    t = table()
    t.to_csv(C.METRICS / "table_dm_tests.csv", index=False)
    print(t.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
