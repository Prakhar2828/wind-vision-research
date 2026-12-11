"""Known-answer CPU replay on the locked historical development partition."""
import platform
from time import perf_counter
from pathlib import Path

import h5py
import numpy as np

from .provenance import catalog, sha256, verify
from .spectral import SpectralPredictor, ensemble, marginal_sigma

REPLAY_IDS = ("wind512", "conditional", "phase", "report24", "fit_source",
              "adapter_predictions", "report25", "ensemble_fixture", "report26")


def read_partition(dataset, dev_ids, train_ids, obs, hid, parent_map):
    """Validate identity before reading. Materialize model inputs and scoring targets separately."""
    order = np.random.default_rng(540055).permutation(512)
    if not (np.array_equal(dev_ids, order[:64]) and np.array_equal(train_ids, order[64:])):
        raise ValueError("Incorrect 448/64 development split or field order")
    with h5py.File(dataset, "r") as h:
        parent = h["original_training_indices"][:]
        if not np.array_equal(parent, parent_map) or len(np.unique(parent)) != 512:
            raise ValueError("Parent-field lineage mismatch")
        xyz, times = h["x_grid"][:], h["t_grid"][:]
        if (xyz.shape != (100, 3) or times.shape != (256,)
                or not np.all(np.isfinite(xyz)) or not np.all(np.diff(times) > 0)):
            raise ValueError("Unexpected historical geometry")
        def tracks(indices):
            return np.stack([h[f"wind_samples/{i}/v1"][indices, :] for i in dev_ids]).astype("f4")
        return tracks(obs), tracks(hid), xyz


def load_models(conditional_path, phase_path):
    import torch
    # Both paths are digest-verified before this function is used. Allow only the
    # NumPy metadata types used by the pinned checkpoint in the weights-only loader.
    dtype_classes = [type(np.dtype(t)) for t in (np.int64, np.float32, np.float64)]
    with torch.serialization.safe_globals([np._core.multiarray._reconstruct, np.ndarray,
                                          np.dtype, *dtype_classes]):
        ck = torch.load(conditional_path, map_location="cpu", weights_only=True)
    phase = torch.load(phase_path, map_location="cpu", weights_only=True)["state_dict"]
    if ck["format"] != "wind_vision_cell24_conditional_adapter_v1":
        raise ValueError("Unrecognized Cell 24 checkpoint")
    arrays = {k: v.detach().numpy() for k, v in ck["state_dict"].items()}
    model = SpectralPredictor(np.asarray(ck["observed_sensor_indices"]),
                              np.asarray(ck["withheld_sensor_indices"]),
                              np.asarray(ck["height_profile_mps"], dtype="f4"),
                              arrays["mean_obs"], arrays["mean_missing"], arrays["analytical_W"], 256)
    adapter = (arrays["Ar"] + 1j * arrays["Ai"], arrays["Br"] + 1j * arrays["Bi"])
    return model, adapter, {k: v.numpy() for k, v in phase.items()}, ck


def replay(root):
    import torch
    started = perf_counter()
    root = Path(root).expanduser()
    records = verify(root, REPLAY_IDS)
    paths = {k: root / r["source_path"] for k, r in records.items()}
    model, adapter, phase, ck = load_models(paths["conditional"], paths["phase"])
    if (ck["dataset_sha256"] != records["wind512"]["sha256"]
            or ck["source_sha256"] != records["fit_source"]["sha256"]):
        raise ValueError("Checkpoint source or training data lineage mismatch")
    spec = catalog()
    if not np.array_equal(model.observed, spec["split"]["observed_sensor_ids"]):
        raise ValueError("Incorrect observation geometry")
    dev = np.asarray(ck["development_field_indices"])
    obs, truth, xyz = read_partition(paths["wind512"], dev, ck["train_field_indices"],
                                     model.observed, model.withheld, spec["inputs"]["wind512"]["parent_id_map"])
    prediction = model.predict(obs)
    adapter_prediction = model.predict(obs, adapter=adapter)
    interior, dc = model.effective_factors(phase["spectral_factor"], phase["dc_factor"])
    sigma = marginal_sigma(interior, dc, model.n_time)
    err = truth.astype("f8") - prediction
    abs_z = np.abs(err) / sigma[:, None]
    metrics = {
        "rmse_mps": float(np.sqrt(np.mean(err ** 2))),
        "coverage90": float(np.mean(abs_z <= 1.6448536269514722)),
        "coverage95": float(np.mean(abs_z <= 1.959963984540054)),
        "analytical_sigma_rms_mps": float(np.sqrt(np.mean(sigma ** 2))),
        "adapter_rmse_mps": float(np.sqrt(np.mean((truth.astype("f8") - adapter_prediction) ** 2))),
    }
    distance = np.linalg.norm(xyz[model.withheld, None] - xyz[None, model.observed], axis=-1)
    weight = 1 / np.maximum(distance, 1e-3) ** 2
    weight /= weight.sum(axis=1, keepdims=True)
    idw = model.profile[model.withheld, None] + np.einsum(
        "mo,bot->bmt", weight, obs - model.profile[model.observed, None])
    metrics["cell24_all_neighbor_idw_rmse_mps"] = float(np.sqrt(np.mean((truth - idw) ** 2)))
    with np.load(paths["adapter_predictions"], allow_pickle=False) as z:
        if not (np.array_equal(z["development_field_indices"], dev)
                and np.array_equal(z["withheld_sensor_indices"], model.withheld)
                and np.array_equal(z["true_withheld_mps"], truth)):
            raise ValueError("Saved Cell 24 predictions have different target identity")
        metrics["adapter_fixture_max_mps"] = float(np.max(np.abs(
            adapter_prediction - z["predicted_withheld_mps"])))
    with np.load(paths["ensemble_fixture"], allow_pickle=False) as z:
        draws = z["conditional_wind_mps"].astype("f8")
        if (draws.shape != (2, 16, 100, 256) or not np.array_equal(z["development_field_ids"], dev[:2])
                or not np.array_equal(z["observed_sensor_indices"], model.observed)
                or not np.array_equal(z["withheld_sensor_indices"], model.withheld)
                or int(z["generation_seed"]) != 490925):
            raise ValueError("Historical Cell 25 fixture identity mismatch")
        metrics["archived_draw_observation_max_mps"] = float(np.max(np.abs(
            draws[:, :, model.observed] - obs[:2, None])))
        metrics["archived_draw_mean_max_mps"] = float(np.max(np.abs(
            draws[:, :, model.withheld].mean(axis=1) - prediction[:2])))
    offset = phase["dc_mean"][model.withheld] - np.einsum(
        "mo,o->m", model.transfer[0].real, phase["dc_mean"][model.observed])
    rng = np.random.default_rng(490925)
    mean_error = obs_error = 0.
    mc_hits = np.zeros(2, dtype=np.int64)
    for i, tracks in enumerate(obs):
        samples = ensemble(model, tracks, interior, dc, offset, rng)
        missing = samples[:, model.withheld]
        mean_error = max(mean_error, float(np.max(np.abs(missing.mean(axis=0) - prediction[i]))))
        obs_error = max(obs_error, float(np.max(np.abs(samples[:, model.observed] - tracks))))
        spread = np.sqrt(np.mean((missing - prediction[i]) ** 2, axis=0))
        for j, zscore in enumerate((1.6448536269514722, 1.959963984540054)):
            mc_hits[j] += np.count_nonzero(np.abs(err[i]) <= zscore * spread)
    metrics.update(cpu_draw_mean_max_mps=mean_error, cpu_draw_observation_max_mps=obs_error,
                   cpu_draw_coverage90=mc_hits[0].item()/truth.size,
                   cpu_draw_coverage95=mc_hits[1].item()/truth.size)
    gates = {
        "spectral_mean": abs(metrics["rmse_mps"] - .594640) <= .0001,
        "analytical_90": abs(metrics["coverage90"] - .8872192382812499) <= .001,
        "analytical_95": abs(metrics["coverage95"] - .9407989501953125) <= .001,
        "adapter_predictions": metrics["adapter_fixture_max_mps"] < 1e-5,
        "observed_tracks": max(obs_error, metrics["archived_draw_observation_max_mps"]) <= 1e-5,
        "ensemble_mean": max(mean_error, metrics["archived_draw_mean_max_mps"]) <= 1e-5,
    }
    return {"scope": "historical development replay", "implementation": "windvision 0.1.0",
            "environment": {"python": platform.python_version(), "platform": platform.platform(),
                            "numpy": np.__version__, "h5py": h5py.__version__, "torch": str(torch.__version__)},
            "wall_seconds": perf_counter() - started,
            "implementation_sha256": {f: sha256(Path(__file__).with_name(f)) for f in
                                      ("replay.py", "spectral.py", "provenance.py", "inputs.json")},
            "n_fields": len(dev), "input_hashes": {k:r["sha256"] for k,r in records.items()},
            "predictor_source": "frozen Cell 24 fitted buffers", "field_ids": dev.tolist(),
            "ensemble_rng": "NumPy PCG64, seed 490925; historical CUDA draws checked only for two saved fields",
            "metrics": metrics, "gates": gates, "passed": all(gates.values())}
