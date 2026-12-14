"""Numerical and release contracts for the shared STRP model."""

import json
import math

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import norm, poisson

from rtsrda.forecast import core, forecast


WEIGHTS = {"Z": {"A": 1.0}, "A": {"Z": 0.75, "B": 0.25}, "B": {"A": 1.0}}
CONFIG = {
    "features": ["道路", "traffic forecast"],
    "threshold": 1.25,
    "power": 1.4,
    "trees": 4,
    "tree_params": {"min_child_samples": 2},
    "rhos": [0, 0.85],
    "qs": [0.3],
}


def example():
    rows = []
    for key, area, counts in [
        ("Z", 4, [0, 0, 0, 1, 2, 6, 15, 16]),
        ("B", 2, [4, 4, 3, 1, 0, 1, 0, 0]),
        ("A", 1, [2, 1, 4, 1, 2, 1, 2, 1]),
    ]:
        for t, count in enumerate(counts + [None], 1):
            rows.append(
                {
                    "area_id": key,
                    "period": t,
                    "area": area,
                    "count": count,
                    "道路": 0.1 * area,
                    "traffic forecast": t % 3,
                }
            )
    return pd.DataFrame(rows).sample(frac=1, random_state=12)


@pytest.fixture(scope="module")
def release():
    return forecast(example(), WEIGHTS, CONFIG)


def test_prior_shap_and_lagged_neighbors(release):
    json.dumps(release, allow_nan=False)
    assert [row["area_id"] for row in release] == ["A", "B", "Z"]
    for row in release:
        params = row["parameters"]
        lag = sum(n["weight"] * n["density"] for n in row["neighbors"])
        assert row["features"]["neighbor_risk_lag1"] == pytest.approx(lag)
        assert row["shap_base"] + sum(row["shap"].values()) == pytest.approx(
            row["tree_log_density"]
        )
        assert row["base_density"] == pytest.approx(math.exp(row["tree_log_density"] + params["a"]))
        assert row["base_count"] == pytest.approx(row["area"] * row["base_density"])
        assert [h["period"] for h in row["history"]] == list(range(2, 9))
        last = row["history"][-1]
        assert row["state_mean"] == pytest.approx(params["rho"] * last["posterior_mean"])
        assert row["state_variance"] == pytest.approx(
            params["rho"] ** 2 * last["posterior_variance"] + params["q"]
        )
        assert set(row["ablations"]) == {"A-S0", "A-S1"}
        assert all(0 <= p <= 1 for p in row["ablations"].values())
    assert release[0]["features"]["neighbor_risk_lag1"] == 3.0
    assert release[-1]["history"][-1]["count"] == 16


def test_probability_recomputed_with_fixed_variance(release):
    for row in release:
        mean, var = row["state_mean"], row["state_variance"]
        count = row["base_count"]
        expected = count * math.exp(mean + var / 2)
        assert row["expected_count"] == pytest.approx(expected)
        assert row["expected_density"] == pytest.approx(expected / row["area"])
        cutoff = math.ceil(row["area"] * CONFIG["threshold"])
        assert row["threshold_count"] == cutoff

        def tail(m):
            def integrand(z):
                rate = count * math.exp(m + z * math.sqrt(var))
                return norm.pdf(z) * poisson.sf(cutoff - 1, rate)

            return quad(integrand, -10, 10)[0]

        assert row["probability"] == pytest.approx(tail(mean), abs=1e-8)
        assert row["neutral_probability"] == pytest.approx(tail(0), abs=1e-8)
        assert row["delta_probability"] == pytest.approx(
            row["probability"] - row["neutral_probability"]
        )
    assert release[-1]["delta_probability"] > 0


def test_memoryless_control_has_no_mean_shift():
    rows = forecast(example(), WEIGHTS, {**CONFIG, "rhos": [0]})
    for row in rows:
        assert row["delta_probability"] == 0
        assert row["probability"] == row["ablations"]["A-S1"]
        assert row["state_variance"] > 0


def test_release_refuses_label_leak_or_wrong_adjacency():
    panel = example()
    panel.loc[panel.period == 9, "count"] = 0
    with pytest.raises(ValueError, match="Target period"):
        forecast(panel, WEIGHTS, CONFIG)
    with pytest.raises(ValueError, match="off-diagonal"):
        forecast(example(), {**WEIGHTS, "A": {"A": 1.0}}, CONFIG)
    with pytest.raises(ValueError, match="features"):
        forecast(example(), WEIGHTS, {**CONFIG, "features": ["count"]})


def test_cutoff_matches_observed_density_at_float_boundary():
    cutoff = core.count_threshold([100, 100, 100], [0.07, np.nextafter(0.07, 1), 0.071])
    np.testing.assert_array_equal(cutoff, [7, 8, 8])
