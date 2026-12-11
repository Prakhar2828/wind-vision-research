"""Joint fidelity diagnostics using existing calibration evidence."""

import json
import inspect
import time

from pathlib import Path
from datetime import datetime

import h5py
import numpy as np

from windvision.provenance import verify, sha256
from windvision.replay import load_models
from windvision.spectral import ensemble, marginal_sigma
from windvision.baselines import (
    idw_weights,
    observed_profile_idw,
)

RUN = Path(
    "experiments/phase-a/calibration-20261207-153216"
)

SEED = 490701
PAIRS = 8
MEMBERS = PAIRS * 2
BATCH = 8

EXPECTED = {
    "calibration_config.json":
        "add5c17364bc92697b417c2435329979e64e921411e5402385a62e55b4ec484f",
    "frozen_predictions.npz":
        "f1138b55dae02c81be26b8ea9519197360d0459bfd79d600cf2b9de6b19c82a1",
    "calibration_models.json":
        "ca5ded20ffe599761758a5ebd269e803ede7fd94cebfcc6e358b129f3145540d",
    "calibration_field_data.npz":
        "021a863b72dd7185dee28705b3ef63247288c5fba05f8e690e96766f3ea8ff6f",
}

LAGS = (1, 6, 12, 24)

BANDS = {
    "low_f1_6": (1, 7),
    "mid_f7_16": (7, 17),
    "upper_f17_64": (17, 65),
    "high_f65_128": (65, 129),
}


def heading(name):
    print("\n" + "=" * 72)
    print(name)
    print("=" * 72)


def write_json(path, obj):
    with path.open("x", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, allow_nan=False)
        f.write("\n")


def write_npz(path, **arrays):
    with path.open("xb") as f:
        np.savez_compressed(f, **arrays)


def anomalies(x):
    return x - x.mean(axis=-1, keepdims=True)


def spatial_correlation(x):
    x = anomalies(x)

    norms = np.sqrt(
        np.sum(x ** 2, axis=-1)
    )

    if np.any(norms <= 1e-12):
        raise ValueError("Degenerate temporal track")

    normalized = x / norms[..., None]

    return np.einsum(
        "...it,...jt->...ij",
        normalized,
        normalized,
    )


def autocorrelation(x, lag):
    x = anomalies(x)

    energy = np.sum(x ** 2, axis=-1)

    if np.any(energy <= 1e-12):
        raise ValueError("Degenerate autocorrelation track")

    return (
        np.sum(
            x[..., :-lag] * x[..., lag:],
            axis=-1,
        ) / energy
    )


def temporal_variance(x):
    return np.mean(
        anomalies(x) ** 2,
        axis=(-2, -1),
    )


def step_rms(x):
    return np.sqrt(
        np.mean(
            np.diff(x, axis=-1) ** 2,
            axis=(-2, -1),
        )
    )


def band_power(x):
    ft = np.fft.rfft(
        anomalies(x),
        axis=-1,
        norm="ortho",
    )

    power = np.abs(ft) ** 2
    power[..., 1:-1] *= 2

    return {
        name: np.mean(
            np.sum(
                power[..., lo:hi],
                axis=-1,
            ),
            axis=-1,
        )
        for name, (lo, hi) in BANDS.items()
    }


def safe_ratio(numerator, denominator):
    if np.any(np.asarray(denominator) <= 1e-12):
        raise ValueError("Degenerate reference denominator")

    return numerator / denominator


def diagnostics(samples, truth):
    """Average member-wise fidelity errors for one field."""

    samples = np.asarray(samples, dtype=np.float64)
    truth = np.asarray(truth, dtype=np.float64)

    if samples.ndim != 3:
        raise ValueError("Expected member x sensor x time")

    if samples.shape[1:] != truth.shape:
        raise ValueError("Prediction/reference mismatch")

    if not np.isfinite(samples).all():
        raise ValueError("Nonfinite predictions")

    if not np.isfinite(truth).all():
        raise ValueError("Nonfinite truth")

    upper = np.triu_indices(truth.shape[0], k=1)

    corr_sample = spatial_correlation(samples)
    corr_truth = spatial_correlation(truth)

    corr_error = np.abs(
        corr_sample - corr_truth[None, :, :]
    )

    step_ratio = safe_ratio(
        step_rms(samples),
        step_rms(truth),
    )

    variance_ratio = safe_ratio(
        temporal_variance(samples),
        temporal_variance(truth),
    )

    result = {
        "spatial_correlation_mae": float(
            corr_error[:, upper[0], upper[1]].mean()
        ),
        "step_rms_ratio": float(step_ratio.mean()),
        "step_rms_ratio_absolute_error": float(
            np.abs(step_ratio - 1).mean()
        ),
        "temporal_variance_ratio": float(
            variance_ratio.mean()
        ),
        "temporal_variance_ratio_absolute_error": float(
            np.abs(variance_ratio - 1).mean()
        ),
    }

    for lag in LAGS:
        error = (
            autocorrelation(samples, lag)
            - autocorrelation(truth, lag)
        )

        result[f"acf_lag_{lag}_mae"] = float(
            np.abs(error).mean()
        )

    sample_power = band_power(samples)
    truth_power = band_power(truth)

    for name in BANDS:
        ratio = safe_ratio(
            sample_power[name],
            truth_power[name],
        )

        result[f"{name}_power_ratio"] = float(
            ratio.mean()
        )

        result[f"{name}_power_ratio_absolute_error"] = float(
            np.abs(ratio - 1).mean()
        )

    return result


def energy_score(samples, truth):
    """Empirical ensemble energy score using RMS distance."""

    count = len(samples)

    observation_term = np.sqrt(
        np.mean(
            (samples - truth[None, :, :]) ** 2,
            axis=(1, 2),
        )
    ).mean()

    pair_sum = 0.0

    for i in range(count):
        for j in range(i):
            pair_sum += np.sqrt(
                np.mean(
                    (samples[i] - samples[j]) ** 2
                )
            )

    return float(
        observation_term - pair_sum / count ** 2
    )


def normalize_ensemble(raw, batch_size):
    raw = np.asarray(raw)

    if raw.shape == (
        MEMBERS, batch_size, 100, 256
    ):
        return raw.transpose(1, 0, 2, 3)

    if raw.shape == (
        batch_size, MEMBERS, 100, 256
    ):
        return raw

    raise RuntimeError(
        f"Unexpected ensemble layout: {raw.shape}"
    )


def self_checks():
    rng = np.random.default_rng(101)
    truth = rng.normal(size=(6, 256))

    identical = truth[None, :, :]

    result = diagnostics(identical, truth)

    for key, value in result.items():
        if key.endswith("_mae") or key.endswith(
            "_absolute_error"
        ):
            np.testing.assert_allclose(
                value, 0, atol=1e-12
            )

        elif key.endswith("_ratio"):
            np.testing.assert_allclose(
                value, 1, atol=1e-12
            )

    assert energy_score(identical, truth) == 0

    shifted = identical + 2.0

    np.testing.assert_allclose(
        energy_score(shifted, truth),
        2.0,
    )

    scaled = diagnostics(
        2 * identical, truth
    )

    np.testing.assert_allclose(
        scaled["step_rms_ratio"],
        2.0,
    )

    np.testing.assert_allclose(
        scaled["temporal_variance_ratio"],
        4.0,
    )

    print("Joint metric known-answer checks: PASS")


def main(archive_root):
    start = time.perf_counter()

    heading("JOINT METRIC SELF-CHECKS")
    self_checks()

    heading("VERIFY FROZEN CALIBRATION ARTIFACTS")

    for name, expected in EXPECTED.items():
        if sha256(RUN / name) != expected:
            raise RuntimeError(
                f"Artifact hash mismatch: {name}"
            )

        print("PASS", name)

    config = json.loads(
        (RUN / "calibration_config.json").read_text()
    )

    calibration = json.loads(
        (RUN / "calibration_models.json").read_text()
    )

    assert calibration["constant"] == calibration["adaptive"]
    assert calibration["adaptive"]["slope"] == 0.0

    multiplier = float(
        np.exp(
            calibration["constant"]["intercept"]
        )
    )

    with np.load(
        RUN / "frozen_predictions.npz",
        allow_pickle=False,
    ) as f:
        ids = f["calibration_parent_ids"].copy()
        observations = f["observed_tracks"].copy()
        frozen_mean = f["predicted_withheld_mean"].copy()
        sigma = f["analytical_sigma"].copy()
        obs = f["observed_sensor_ids"].copy()
        hid = f["withheld_sensor_ids"].copy()

    with np.load(
        RUN / "calibration_field_data.npz",
        allow_pickle=False,
    ) as f:
        truth = f["withheld_truth"].copy()

        np.testing.assert_array_equal(
            ids,
            f["calibration_parent_ids"],
        )

    np.testing.assert_array_equal(
        ids,
        config["calibration_parent_ids"],
    )

    assert len(ids) == len(np.unique(ids)) == 256

    assert not np.intersect1d(
        ids,
        config["excluded_parent_ids"],
    ).size

    assert observations.shape == (256, 40, 256)
    assert truth.shape == frozen_mean.shape
    assert truth.shape == (256, 60, 256)

    heading("VERIFY HISTORICAL SPECTRAL MODEL")

    records = verify(
        archive_root,
        ["conditional", "phase", "wind512"],
    )

    paths = {
        key: archive_root / value["source_path"]
        for key, value in records.items()
    }

    model, adapter, phase, ck = load_models(
        paths["conditional"],
        paths["phase"],
    )

    np.testing.assert_array_equal(
        model.observed, obs
    )

    np.testing.assert_array_equal(
        model.withheld, hid
    )

    interior, dc = model.effective_factors(
        np.asarray(phase["spectral_factor"]),
        np.asarray(phase["dc_factor"]),
    )

    recomputed_sigma = marginal_sigma(
        interior, dc, model.n_time
    )

    np.testing.assert_allclose(
        np.asarray(recomputed_sigma).reshape(-1),
        sigma.reshape(-1),
        rtol=0,
        atol=1e-8,
    )

    with h5py.File(paths["wind512"], "r") as h5:
        xyz = np.asarray(h5["x_grid"])
        times = np.asarray(h5["t_grid"])

    print("Frozen marginal variance: PASS")
    print("Constant multiplier:", multiplier)
    print("Ensemble API:", inspect.signature(ensemble))

    heading("FREEZE JOINT EVALUATION CONFIGURATION")

    out = Path(
        "experiments/phase-a/joint-fidelity-"
        + datetime.now().strftime("%Y%m%d-%H%M%S")
    )

    out.mkdir(parents=True, exist_ok=False)

    weights = idw_weights(
        xyz, obs, hid, k=4, power=2.0
    )

    idw = observed_profile_idw(
        observations, xyz, obs, hid, weights
    )

    methods = [
        "observed_profile_idw",
        "spectral_mean",
        "uncalibrated_ensemble",
        "constant_calibrated_ensemble",
    ]

    experiment = {
        "role": "calibration_cohort_joint_fidelity_diagnostic",
        "parent_ids": ids.tolist(),
        "fields": len(ids),
        "ensemble_seed": SEED,
        "ensemble_members": MEMBERS,
        "antithetic_pairs": PAIRS,
        "batch_size": BATCH,
        "constant_multiplier": multiplier,
        "conditional_dc_offset": "zero_to_preserve_frozen_mean",
        "comparison": "common_random_numbers",
        "methods": methods,
        "metrics_scope": "60 withheld sensors",
        "autocorrelation_lags": list(LAGS),
        "frequency_bands": BANDS,
        "energy_score_distance": "RMS over sensors and time",
        "source_artifacts": EXPECTED,
        "approved_model_inputs": records,
        "script_sha256": sha256(Path(__file__)),
        "spectral_source_sha256": sha256(
            Path("src/windvision/spectral.py")
        ),
        "independent_confirmation": False,
    }

    write_json(
        out / "joint_fidelity_config.json",
        experiment,
    )

    heading("EVALUATE JOINT FIDELITY")

    rng = np.random.default_rng(SEED)

    results = {
        name: [] for name in methods
    }

    preview_base = []
    preview_scaled = []

    max_base_mean_error = 0.0
    max_scaled_mean_error = 0.0

    for start_index in range(0, len(ids), BATCH):
        stop = min(start_index + BATCH, len(ids))
        batch_size = stop - start_index

        observed_batch = observations[start_index:stop]

        raw = ensemble(
            model,
            observed_batch,
            interior,
            dc,
            np.zeros(len(hid)),
            rng,
            pairs=PAIRS,
        )

        full = normalize_ensemble(
            raw, batch_size
        )

        assert np.isfinite(full).all()

        np.testing.assert_array_equal(
            full[:, :, obs, :],
            np.broadcast_to(
                observed_batch[:, None, :, :],
                (
                    batch_size,
                    MEMBERS,
                    len(obs),
                    256,
                ),
            ),
        )

        base = full[:, :, hid, :]

        means = frozen_mean[start_index:stop]

        base_mean_error = float(
            np.max(
                np.abs(
                    base.mean(axis=1) - means
                )
            )
        )

        max_base_mean_error = max(
            max_base_mean_error,
            base_mean_error,
        )

        if base_mean_error > 1e-5:
            raise RuntimeError(
                "Uncalibrated ensemble violates frozen mean"
            )

        scaled = (
            means[:, None, :, :]
            + multiplier
            * (base - means[:, None, :, :])
        )

        scaled_mean_error = float(
            np.max(
                np.abs(
                    scaled.mean(axis=1) - means
                )
            )
        )

        max_scaled_mean_error = max(
            max_scaled_mean_error,
            scaled_mean_error,
        )

        if scaled_mean_error > 1e-5:
            raise RuntimeError(
                "Calibrated ensemble violates frozen mean"
            )

        for j in range(batch_size):
            i = start_index + j

            predictions = {
                "observed_profile_idw": idw[i:i+1],
                "spectral_mean": frozen_mean[i:i+1],
                "uncalibrated_ensemble": base[j],
                "constant_calibrated_ensemble": scaled[j],
            }

            for name, samples in predictions.items():
                values = diagnostics(
                    samples, truth[i]
                )

                values["energy_score_mps"] = energy_score(
                    samples, truth[i]
                )

                results[name].append(values)

            if i < 4:
                preview_base.append(base[j].copy())
                preview_scaled.append(scaled[j].copy())

        print(
            f"Completed {stop}/{len(ids)} fields",
            flush=True,
        )

    heading("JOINT FIDELITY RESULTS")

    metrics = list(
        results[methods[0]][0]
    )

    arrays = np.array([
        [
            [entry[key] for key in metrics]
            for entry in results[name]
        ]
        for name in methods
    ])

    assert arrays.shape == (
        len(methods), len(ids), len(metrics)
    )

    assert np.isfinite(arrays).all()

    summary = {}

    for m, name in enumerate(methods):
        summary[name] = {
            key: float(arrays[m, :, k].mean())
            for k, key in enumerate(metrics)
        }

        print("\nMETHOD:", name)
        print(json.dumps(summary[name], indent=2))

    heading("CONSTANT CALIBRATION FIDELITY CHECK")

    base_summary = summary["uncalibrated_ensemble"]
    scaled_summary = summary["constant_calibrated_ensemble"]

    correlation_change = (
        scaled_summary["spatial_correlation_mae"]
        - base_summary["spatial_correlation_mae"]
    )

    step_change = (
        scaled_summary["step_rms_ratio_absolute_error"]
        - base_summary["step_rms_ratio_absolute_error"]
    )

    checks = {
        "spatial_correlation_mae_change":
            correlation_change,
        "step_rms_ratio_absolute_error_change":
            step_change,
        "spatial_correlation_deterioration_limit":
            0.02,
        "step_rms_deterioration_limit":
            0.05,
        "descriptive_spatial_check_passed":
            correlation_change <= 0.02,
        "descriptive_step_check_passed":
            step_change <= 0.05,
        "maximum_uncalibrated_mean_error_mps":
            max_base_mean_error,
        "maximum_calibrated_mean_error_mps":
            max_scaled_mean_error,
        "observed_histories_preserved": True,
    }

    print(json.dumps(checks, indent=2))

    heading("PRESERVE DASHBOARD EVIDENCE")

    metric_path = out / "joint_field_metrics.npz"

    write_npz(
        metric_path,
        parent_ids=ids,
        methods=np.asarray(methods),
        metric_names=np.asarray(metrics),
        values=arrays,
    )

    preview_path = out / "dashboard_preview_fields.npz"

    write_npz(
        preview_path,
        parent_ids=ids[:4],
        xyz=xyz,
        times=times,
        observed_sensor_ids=obs,
        withheld_sensor_ids=hid,
        observations=observations[:4],
        withheld_truth=truth[:4],
        idw_predictions=idw[:4],
        spectral_predictions=frozen_mean[:4],
        uncalibrated_samples=np.stack(preview_base),
        calibrated_samples=np.stack(preview_scaled),
        analytical_sigma=sigma,
        calibrated_sigma=sigma * multiplier,
    )

    report = {
        "role": "calibration_cohort_descriptive_evaluation",
        "fields": len(ids),
        "ensemble_members": MEMBERS,
        "metrics": summary,
        "descriptive_fidelity_checks": checks,
        "config_sha256": sha256(
            out / "joint_fidelity_config.json"
        ),
        "field_metrics_sha256": sha256(metric_path),
        "dashboard_preview_sha256": sha256(preview_path),
        "elapsed_seconds": time.perf_counter() - start,
        "independent_confirmation": False,
        "simulator_parity_established": False,
        "fresh_reference_fields_generated": False,
        "limitations": [
            "Evaluation uses existing calibration cohort.",
            "Stochastic ensembles are predictive samples, not new reference data.",
            "Ensembles are centered on the analytical conditional mean.",
            "Joint diagnostics do not establish physical distribution equivalence.",
            "No real-world validation.",
        ],
    }

    write_json(
        out / "joint_fidelity_summary.json",
        report,
    )

    print("\n=== JOINT FIDELITY COMPLETE ===")
    print(json.dumps(report, indent=2))
    print("\nSaved:", out)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    main(parser.parse_args().archive)
