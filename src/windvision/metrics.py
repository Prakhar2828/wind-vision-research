"""Field-level point and marginal probabilistic scores."""
import numpy as np

INTERVALS = (
    (0.50, 0.6744897501960817),
    (0.80, 1.2815515655446004),
    (0.90, 1.6448536269514722),
    (0.95, 1.9599639845400540),
)


def probabilistic_scores(truth, mean, sigma):
    truth = np.asarray(truth, dtype=np.float64)
    mean = np.asarray(mean, dtype=np.float64)
    sigma = np.broadcast_to(
        np.asarray(sigma, dtype=np.float64),
        truth.shape
    )

    if truth.ndim != 3 or truth.shape != mean.shape:
        raise ValueError("Incompatible prediction shapes")

    if not all(np.isfinite(v).all() for v in (truth, mean, sigma)):
        raise ValueError("Nonfinite scoring inputs")

    if np.any(sigma <= 0):
        raise ValueError("Uncertainty must be positive")

    error = np.abs(truth - mean)
    wis = 0.5 * error

    result = {
        "field_mse": np.mean(
            error**2, axis=(1, 2)
        )
    }

    for nominal, z in INTERVALS:
        alpha = 1.0 - nominal
        half_width = z * sigma
        width = 2.0 * half_width

        interval_score = (
            width
            + (2.0 / alpha)
            * np.maximum(error - half_width, 0.0)
        )

        wis += (alpha / 2.0) * interval_score

        label = str(round(nominal * 100))

        result[f"field_coverage{label}"] = np.mean(
            error <= half_width, axis=(1, 2)
        )

        result[f"field_width{label}"] = np.mean(
            width, axis=(1, 2)
        )

    result["field_wis"] = np.mean(
        wis / (len(INTERVALS) + 0.5),
        axis=(1, 2)
    )

    return result


def paired_improvement(
    baseline, candidate, samples=5000, seed=490457
):
    baseline = np.asarray(baseline, dtype=np.float64)
    candidate = np.asarray(candidate, dtype=np.float64)

    if baseline.ndim != 1 or baseline.shape != candidate.shape:
        raise ValueError("Expected matched field scores")

    if not all(np.isfinite(v).all() for v in (baseline, candidate)):
        raise ValueError("Nonfinite field scores")

    if len(baseline) < 2 or baseline.mean() <= 0:
        raise ValueError("Invalid reference scores")

    delta = baseline - candidate

    indices = np.random.default_rng(seed).integers(
        0, len(delta), size=(samples, len(delta))
    )

    distribution = delta[indices].mean(axis=1)

    return {
        "absolute_improvement": float(delta.mean()),
        "improvement_percent": float(
            100.0 * delta.mean() / baseline.mean()
        ),
        "paired_95pct_ci": np.quantile(
            distribution, [0.025, 0.975]
        ).tolist(),
        "fields_improved": int(np.sum(delta > 0))
    }


def gaussian_crps(truth, mean, sigma):
    """Pointwise Gaussian CRPS, in original physical units."""
    import math
    import numpy as np

    truth, mean, sigma = np.broadcast_arrays(
        np.asarray(truth, dtype=np.float64),
        np.asarray(mean, dtype=np.float64),
        np.asarray(sigma, dtype=np.float64),
    )

    if (
        not np.isfinite(truth).all()
        or not np.isfinite(mean).all()
        or not np.isfinite(sigma).all()
        or np.any(sigma <= 0)
    ):
        raise ValueError("Invalid Gaussian predictive distribution")

    z = (truth - mean) / sigma

    if not np.isfinite(z).all():
        raise ValueError("Nonfinite standardized error")

    erf = np.fromiter(
        (math.erf(float(x) / math.sqrt(2))
         for x in z.flat),
        dtype=np.float64,
        count=z.size,
    ).reshape(z.shape)

    pdf = np.exp(-0.5 * z ** 2) / math.sqrt(2 * math.pi)

    return sigma * (
        z * erf
        + 2 * pdf
        - 1 / math.sqrt(math.pi)
    )


def paired_pooled_rmse(baseline_mse, candidate_mse, samples=5000, seed=490457):
    """Paired field bootstrap for a difference of pooled RMSEs."""
    baseline = np.asarray(baseline_mse, dtype=np.float64)
    candidate = np.asarray(candidate_mse, dtype=np.float64)
    if baseline.ndim != 1 or candidate.shape != baseline.shape or len(baseline) < 2:
        raise ValueError("Expected matched field MSE arrays")
    if any(not np.all(np.isfinite(a) & (a >= 0)) for a in (baseline, candidate)):
        raise ValueError("Invalid field MSE")
    if samples < 2 or baseline.mean() == 0:
        raise ValueError("A positive baseline and at least two resamples are required")
    draws = np.random.default_rng(seed).integers(0, len(baseline), (samples, len(baseline)))
    distribution = np.sqrt(baseline[draws].mean(axis=1)) - np.sqrt(candidate[draws].mean(axis=1))
    reference = float(np.sqrt(baseline.mean()))
    rmse = float(np.sqrt(candidate.mean()))
    improvement = 100 * (reference - rmse) / reference
    ci = np.quantile(distribution, [0.025, 0.975]).tolist()
    return {"baseline_rmse_mps": reference, "candidate_rmse_mps": rmse,
            "absolute_improvement_mps": reference - rmse, "improvement_percent": improvement,
            "paired_95pct_ci_mps": ci, "fields_improved": int((candidate < baseline).sum()),
            "point_gate_passed": improvement >= 5 and ci[0] > 0}
