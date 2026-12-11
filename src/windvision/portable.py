"""Portable inference for the frozen Wind VISION spectral model."""

import json

from dataclasses import dataclass
from pathlib import Path

import numpy as np

from windvision.provenance import sha256
from windvision.spectral import (
    SpectralPredictor,
    ensemble,
    marginal_sigma,
)


MODEL_KEYS = (
    "observed",
    "withheld",
    "profile",
    "mean_obs",
    "mean_missing",
    "transfer",
    "n_time",
)


@dataclass(frozen=True)
class PortableModel:
    predictor: SpectralPredictor
    interior: np.ndarray
    dc: np.ndarray
    xyz: np.ndarray
    times: np.ndarray
    sigma: np.ndarray
    multiplier: float
    model_sha256: str

    @classmethod
    def load(cls, directory):
        directory = Path(directory)

        manifest = json.loads(
            (directory / "model_manifest.json").read_text()
        )

        if manifest["schema_version"] != 1:
            raise ValueError("Unsupported model schema")

        path = directory / "spectral_model.npz"

        digest = sha256(path)

        if digest != manifest["model_sha256"]:
            raise ValueError("Model checksum mismatch")

        with np.load(path, allow_pickle=False) as f:
            data = {
                name: f[name].copy()
                for name in f.files
            }

        for name, value in data.items():
            if value.dtype.kind not in "iufc":
                raise ValueError(
                    f"Unsupported model array: {name}"
                )

            if not np.isfinite(value).all():
                raise ValueError(
                    f"Nonfinite model array: {name}"
                )

        if "observed" not in data or "withheld" not in data:
            raise ValueError("Missing sensor IDs")
        obs = data["observed"]
        hid = data["withheld"]

        if obs.dtype.kind not in "iu":
            raise ValueError("Invalid observation IDs")

        if hid.dtype.kind not in "iu":
            raise ValueError("Invalid withheld IDs")

        shapes = {"observed": (40,), "withheld": (60,), "xyz": (100, 3),
                  "times": (256,), "transfer": (129, 60, 40), "profile": (100,),
                  "mean_obs": (129, 40), "mean_missing": (129, 60), "sigma": (60,),
                  "interior": (127, 60, 100), "dc": (60, 100),
                  "n_time": (), "multiplier": ()}
        if set(data) != set(shapes) or any(data[k].shape != v for k, v in shapes.items()):
            raise ValueError("Invalid model array names or shapes")
        if not np.array_equal(np.sort(np.r_[obs, hid]), np.arange(100)):
            raise ValueError("Sensor IDs must partition the grid")
        real_keys = set(shapes) - {"mean_obs", "mean_missing", "transfer", "interior"}
        if any(np.iscomplexobj(data[k]) for k in real_keys):
            raise ValueError("Unexpected complex model metadata")
        if data["n_time"].dtype.kind not in "iu" or int(data["n_time"]) != 256:
            raise ValueError("Invalid sample count")
        if not np.all(np.diff(data["times"]) > 0) or len(np.unique(data["xyz"], axis=0)) != 100:
            raise ValueError("Invalid model geometry or time grid")

        kwargs = {
            key: data[key]
            for key in MODEL_KEYS
        }

        kwargs["n_time"] = int(kwargs["n_time"])

        predictor = SpectralPredictor(**kwargs)

        interior = data["interior"]
        dc = data["dc"]
        sigma = data["sigma"]

        if np.any(sigma <= 0):
            raise ValueError("Invalid analytical spread")

        if not np.allclose(marginal_sigma(interior, dc, 256), sigma, rtol=0, atol=1e-8):
            raise ValueError("Analytical spread does not match factors")

        multiplier = float(data["multiplier"])

        if not np.isfinite(multiplier) or multiplier <= 0:
            raise ValueError("Invalid calibration multiplier")

        return cls(
            predictor=predictor,
            interior=interior,
            dc=dc,
            xyz=data["xyz"],
            times=data["times"],
            sigma=sigma,
            multiplier=multiplier,
            model_sha256=digest,
        )

    def reconstruct(
        self,
        observed,
        sensor_ids,
        coordinates,
        times,
        *,
        calibrated=True,
        pairs=8,
        seed=490701,
    ):
        """Reconstruct one observation-only wind field."""

        if np.iscomplexobj(observed):
            raise ValueError("Wind observations must be real-valued")
        observed = np.asarray(observed, dtype=np.float64)

        model = self.predictor
        obs = model.observed
        hid = model.withheld

        if observed.shape != (40, 256):
            raise ValueError(
                "Expected observed tracks with shape (40, 256)"
            )

        if not np.isfinite(observed).all():
            raise ValueError("Nonfinite observations")

        sensor_ids = np.asarray(sensor_ids)

        if sensor_ids.dtype.kind not in "iu":
            raise ValueError("Sensor IDs must be integers")

        if not np.array_equal(sensor_ids, obs):
            raise ValueError("Observation sensor ordering differs from the model")
        if not np.array_equal(coordinates, self.xyz[obs]):
            raise ValueError("Observation geometry differs from the model")
        if not np.array_equal(times, self.times):
            raise ValueError("Observation time grid differs from the model")
        if type(pairs) is not int or not 0 <= pairs <= 64:
            raise ValueError("Expected 0 to 64 antithetic pairs")
        if isinstance(seed, (bool, np.bool_)) or not isinstance(seed, (int, np.integer)) or not 0 <= seed < 2**64:
            raise ValueError("Seed must be an unsigned 64-bit integer")

        mean_missing = model.predict(
            observed[None]
        )[0]

        if mean_missing.shape != (60, 256):
            raise RuntimeError("Unexpected predictor output")

        if not np.isfinite(mean_missing).all():
            raise RuntimeError("Nonfinite predicted mean")

        full_mean = np.empty((100, 256))

        full_mean[obs] = observed
        full_mean[hid] = mean_missing

        scale = self.multiplier if calibrated else 1.0

        full_sigma = np.zeros(100)
        full_sigma[hid] = self.sigma * scale

        result = {
            "mean": full_mean,
            "sigma": full_sigma,
            "lower90": (
                full_mean
                - 1.6448536269514722 * full_sigma[:, None]
            ),
            "upper90": (
                full_mean
                + 1.6448536269514722 * full_sigma[:, None]
            ),
            "lower95": (
                full_mean
                - 1.959963984540054 * full_sigma[:, None]
            ),
            "upper95": (
                full_mean
                + 1.959963984540054 * full_sigma[:, None]
            ),
            "observed_sensor_ids": obs,
            "withheld_sensor_ids": hid,
            "xyz": self.xyz,
            "times": self.times,
            "calibration_multiplier": np.asarray(scale),
            "model_sha256": np.asarray(self.model_sha256),
            "seed": np.asarray(seed),
        }

        if pairs:
            raw = ensemble(
                model,
                observed,
                self.interior,
                self.dc,
                np.zeros(len(hid)),
                np.random.default_rng(seed),
                pairs=pairs,
            )

            samples = np.asarray(raw).copy()

            if samples.shape != (2 * pairs, 100, 256):
                raise RuntimeError("Unexpected ensemble shape")

            samples[:, hid] = (
                mean_missing[None]
                + scale
                * (
                    samples[:, hid]
                    - mean_missing[None]
                )
            )

            if not np.array_equal(samples[:, obs], np.broadcast_to(observed, samples[:, obs].shape)):
                raise RuntimeError("Ensemble altered observed tracks")
            if not np.allclose(samples.mean(axis=0), full_mean, rtol=0, atol=1e-10):
                raise RuntimeError("Ensemble mean differs from the predicted mean")

            if not np.isfinite(samples).all():
                raise RuntimeError("Nonfinite ensemble")

            result["samples"] = samples

        return result
