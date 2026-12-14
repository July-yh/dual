"""One STRP release, using the same tree, filter and calibration as the research run."""

from importlib import import_module

import numpy as np
import pandas as pd

# The original directory name starts with a digit. Import without mutating sys.path.
core = import_module("forecasting.02_code.dynamic_tweedie_state_space")
NEIGHBOR = "neighbor_risk_lag1"


def _prepare(panel, weights, features):
    """Align the complete panel, shift observed densities, then discard the warm-up."""
    if (
        not features
        or len(set(features)) != len(features)
        or set(features) & {"area_id", "period", "area", "count", NEIGHBOR, core.COUNT, core.RISK}
    ):
        raise ValueError("Use distinct, as-of baseline features only")
    data = panel.sort_values(["period", "area_id"], ignore_index=True)
    ids = sorted(data.area_id.unique())
    periods = data.period.unique()
    if (
        len(periods) < 3
        or np.any(np.diff(periods) != 1)
        or data.duplicated(["period", "area_id"]).any()
        or len(data) != len(ids) * len(periods)
    ):
        raise ValueError("Require consecutive complete periods and an unlabeled target")
    data["count"] = data["count"].astype(float)
    if not data["count"].iloc[-len(ids) :].isna().all():
        raise ValueError("Target period must have no observed count")
    counts = data["count"].iloc[: -len(ids)].to_numpy()
    if not np.isfinite(counts).all() or (counts < 0).any() or (counts != np.rint(counts)).any():
        raise ValueError("All historical counts must be nonnegative integers")
    if (
        not np.isfinite(data.area).all()
        or (data.area <= 0).any()
        or data.groupby("area_id").area.nunique().ne(1).any()
    ):
        raise ValueError("Each area must have a fixed positive size")

    matrix = np.zeros((len(ids), len(ids)))
    index = {key: j for j, key in enumerate(ids)}
    if set(weights) != set(ids):
        raise ValueError("Weights must match the panel")
    for key, row in weights.items():
        for neighbor, weight in row.items():
            if neighbor not in index or neighbor == key or not np.isfinite(weight) or weight <= 0:
                raise ValueError("Expected positive, off-diagonal weights for known neighbors")
            matrix[index[key], index[neighbor]] = weight
    if not np.allclose(matrix.sum(axis=1), 1, rtol=0, atol=1e-9):
        raise ValueError("Each row of neighborhood weights must sum to 1")

    # Sort order is period-major, then area_id. No target outcome enters any feature.
    densities = (data["count"] / data.area).to_numpy().reshape(-1, len(ids))
    observed = densities[:-1]
    if not np.isfinite(observed).all():
        raise ValueError("Non-finite historical accident density")
    data = data.iloc[len(ids) :].copy()
    data[NEIGHBOR] = (observed @ matrix.T).ravel()
    # Keep public feature names independent of LightGBM's column-name restrictions.
    x = data[features + [NEIGHBOR]].copy()
    x.columns = [f"x{j}" for j in range(x.shape[1])]
    frame = x.assign(street_id=data.area_id, week=data.period)
    frame[core.AREA], frame[core.COUNT] = data.area, data["count"]
    frame[core.RISK] = densities[1:].ravel()
    train, target = frame.iloc[: -len(ids)], frame.iloc[-len(ids) :]
    if not np.isfinite(target[x.columns].to_numpy(float)).all():
        raise ValueError("Target features must be available at issue time")
    return train, target, list(x.columns), dict(zip(ids, observed[-1].tolist()))


def forecast(
    panel: pd.DataFrame, weights: dict, config: dict, *, with_distributions=False
) -> list[dict]:
    """Fit through t and issue t+1 forecasts. Last-period counts must be blank.

    Callers provide as-of covariates and a fixed density threshold. At least period 1
    is omitted from fitting, as its preceding neighborhood density is unavailable.
    Historical baselines are refitted diagnostics, not out-of-sample forecasts.
    """
    features = list(config["features"])
    threshold = config["threshold"]
    if not np.isfinite(threshold) or threshold <= 0:
        raise ValueError("A positive, finite density threshold is required")
    train, target, columns, recent = _prepare(panel, weights, features)
    first = config.get("training_start", 2)
    if type(first) is not int or not 2 <= first <= train.week.max():
        raise ValueError("training_start must be between 2 and the last observed period")
    train = train.loc[train.week >= first]
    ids = list(recent)
    power, trees = config.get("power", 1.5), config.get("trees", 60)
    study = core.Study(
        powers=(power,),
        trees=(trees,),
        extra_state_pairs=tuple(tuple(pair) for pair in config.get("extra_state_pairs", [])),
        rhos=tuple(config.get("rhos", core.Study.rhos)),
        qs=tuple(config.get("qs", core.Study.qs)),
    )
    study.validate()
    model = core.TweedieGBM(columns, power, trees, study.threads, config.get("tree_params"))
    model.fit(train)
    blocks = model.blocks(train, ids)
    values = target[columns]
    f = model.model.predict(values, raw_score=True)
    contributions = model.model.predict(values, pred_contrib=True)
    if not np.allclose(contributions.sum(axis=1), f, atol=1e-7, rtol=1e-7):
        raise ArithmeticError("TreeSHAP must reconstruct the structural log density")

    fits, _ = core.calibrate_states(blocks, study)
    filt = core.LatentStateFilter(study.nodes)
    areas = target[core.AREA].to_numpy(float)
    cutoffs = core.count_threshold(areas, threshold)
    # S0 and S1 have rho=0. Their prior means are zero and their variances are q.
    distributions = {}
    for kind in ("S0", "S1"):
        fit = fits[kind]
        prior = filt.forecast(
            areas, f + fit["a"], np.zeros_like(f), np.full_like(f, fit["q"]), threshold
        )
        distributions[f"A-{kind}"] = (
            prior,
            f + fit["a"],
            np.zeros_like(f),
            np.full_like(f, fit["q"]),
        )

    a, rho, q = (float(fits["S2"][key]) for key in ("a", "rho", "q"))
    _, (m, v), trace = filt.filter_history(blocks, a, rho, q, save=True)
    mean, variance = rho * m, rho**2 * v + q
    prediction = filt.forecast(areas, f + a, mean, variance, threshold)
    neutral = filt.forecast(areas, f + a, np.zeros_like(mean), variance, threshold)
    distributions["A-S2"] = (prediction, f + a, mean, variance)
    distributions["state_mean_zero"] = (neutral, f + a, np.zeros_like(mean), variance)
    # Align refiltered moments with the observations and the same origin's baseline.
    trace["count"] = train[core.COUNT].to_numpy(int)
    trace["density"] = train[core.RISK].to_numpy(float)
    trace["base_count"] = np.concatenate([b["area"] * core.safe_exp(b["f"] + a) for b in blocks])
    trace = trace.rename(
        columns={
            "history_week": "period",
            "prior_m": "prior_mean",
            "prior_P": "prior_variance",
            "posterior_m": "posterior_mean",
            "posterior_P": "posterior_variance",
        }
    )
    history = {
        key: part.drop(columns="street_id").to_dict("records")
        for key, part in trace.groupby("street_id")
    }
    names = features + [NEIGHBOR]
    rows = []
    for i, key in enumerate(ids):
        prob = float(prediction["high_risk_probability"][i])
        ref = float(neutral["high_risk_probability"][i])
        base = float(core.safe_exp(f[i] + a))
        rows.append(
            {
                "area_id": key,
                "area": float(areas[i]),
                "threshold_count": int(cutoffs[i]),
                "probability": prob,
                "neutral_probability": ref,
                "delta_probability": prob - ref,
                "expected_count": float(prediction["count_pred"][i]),
                "expected_density": float(prediction["risk_pred"][i]),
                "zero_probability": float(prediction["zero_probability"][i]),
                "interval": [
                    int(prediction[k][i]) for k in ("interval_low_count", "interval_high_count")
                ],
                "base_density": base,
                "base_count": float(areas[i] * base),
                "state_mean": float(mean[i]),
                "state_variance": float(variance[i]),
                "tree_log_density": float(f[i]),
                "shap_base": float(contributions[i, -1]),
                "shap": dict(zip(names, contributions[i, :-1].tolist())),
                "features": dict(zip(names, values.iloc[i].to_numpy(float).tolist())),
                "history": history[key],
                "neighbors": [
                    {"area_id": n, "weight": float(w), "density": recent[n]}
                    for n, w in sorted(weights[key].items())
                ],
                "parameters": {
                    "a": a,
                    "rho": rho,
                    "q": q,
                    "power": power,
                    "trees": trees,
                    "nodes": study.nodes,
                },
                "ablations": {
                    name: float(distributions[name][0]["high_risk_probability"][i])
                    for name in ("A-S0", "A-S1")
                },
            }
        )
        if with_distributions:
            # Frozen prior summaries for the evaluator. No outcome enters this function.
            rows[-1]["count_models"] = {
                name: dict(
                    log_baseline=float(np.log(areas[i]) + b[i]),
                    state_mean=float(mu[i]),
                    state_variance=float(var[i]),
                    density=float(pred["risk_pred"][i]),
                    low=int(pred["interval_low_count"][i]),
                    high=int(pred["interval_high_count"][i]),
                )
                for name, (pred, b, mu, var) in distributions.items()
            }
    return rows
