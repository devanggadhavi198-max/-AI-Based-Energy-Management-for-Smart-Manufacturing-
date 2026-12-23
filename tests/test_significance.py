"""Diebold-Mariano test behaves as expected on constructed error series."""
import numpy as np

from src.significance import dm_test


def test_identical_errors_give_zero_statistic():
    e = np.random.default_rng(0).normal(size=500)
    mean_d, stat, p = dm_test(e, e, "absolute", lag=5)
    assert mean_d == 0 and stat == 0 and p == 1.0


def test_clearly_better_model_is_detected():
    rng = np.random.default_rng(1)
    small, large = rng.normal(0, 1, 2000), rng.normal(0, 3, 2000)
    _, stat, p = dm_test(small, large, "squared", lag=5)
    assert stat < 0 and p < 0.01
