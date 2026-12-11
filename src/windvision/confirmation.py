"""Locked, two-step point confirmation interface for approved independent inputs."""
import argparse
import json
from pathlib import Path

import numpy as np

from .baselines import idw_weights, observed_profile_idw
from .metrics import paired_pooled_rmse, probabilistic_scores
from .portable import PortableModel
from .provenance import catalog, save_new, sha256


def load_fields(path, digest, keys):
    if sha256(path) != digest:
        raise ValueError(f"Input checksum mismatch for {path.name}")
    with np.load(path, allow_pickle=False) as z:
        if set(z.files) != set(keys):
            raise ValueError(f"Unexpected arrays in {path.name}")
        return {key: z[key] for key in keys}


def validate_protocol(spec):
    if spec["schema_version"] != 1 or not spec["independence_evidence"]:
        raise ValueError("A frozen protocol and documented independence evidence are required")
    if spec["role"] not in ("development", "confirmation"):
        raise ValueError("Unknown cohort role")
    expected = 128 if spec["role"] == "development" else 256
    ids = spec["field_ids"]
    if (len(ids) != expected or len(set(ids)) != expected
            or not all(isinstance(key, str) and key for key in ids)):
        raise ValueError("Invalid cohort field identifiers")
    if spec["role"] == "confirmation":
        dev_ids = spec["development_field_ids"]
        if len(set(dev_ids)) != 128 or set(dev_ids) & set(ids):
            raise ValueError("Confirmation and development fields must be disjoint")
    sealed = {row["sha256"] for row in catalog()["sealed_exclusions"]}
    if sealed.intersection((spec["observations_sha256"], spec["truth_sha256"],
                            spec["reference_source_sha256"])):
        raise ValueError("Historical final evaluation is sealed")
    return ids


def check_ids(actual, expected):
    if actual.dtype.kind != "U" or actual.tolist() != expected:
        raise ValueError("Cohort field identity or order differs from frozen protocol")


def predict(spec, model, observations):
    ids = validate_protocol(spec)
    if model.model_sha256 != spec["model_sha256"]:
        raise ValueError("Model differs from frozen protocol")
    tracks = observations["observed"]
    check_ids(observations["field_ids"], ids)
    obs, hid = model.predictor.observed, model.predictor.withheld
    if (not np.array_equal(observations["sensor_ids"], obs)
            or not np.array_equal(observations["coordinates"], model.xyz[obs])
            or not np.array_equal(observations["times"], model.times)
            or tracks.shape != (len(ids), len(obs), len(model.times))):
        raise ValueError("Incompatible observation geometry or track shape")
    weights = idw_weights(model.xyz, obs, hid, k=4, power=2)
    return {"field_ids": np.asarray(ids), "spectral": model.predictor.predict(tracks),
            "baseline": observed_profile_idw(tracks, model.xyz, obs, hid, weights),
            "sigma": model.sigma * model.multiplier, "withheld_sensor_ids": hid}


def score(spec, predictions, truth):
    ids = validate_protocol(spec)
    check_ids(predictions["field_ids"], ids)
    check_ids(truth["field_ids"], ids)
    if not np.array_equal(truth["withheld_sensor_ids"], predictions["withheld_sensor_ids"]):
        raise ValueError("Incompatible withheld sensor ordering")
    target = truth["withheld"]
    estimates = probabilistic_scores(target, predictions["spectral"], predictions["sigma"][:, None])
    if target.shape != predictions["baseline"].shape:
        raise ValueError("Unexpected baseline shape")
    baseline_mse = np.mean((target - predictions["baseline"])**2, axis=(1, 2))
    point = paired_pooled_rmse(baseline_mse, estimates["field_mse"])
    return {"role": spec["role"], "fields": len(ids), "point": point,
            "marginal": {k.removeprefix("field_"): float(v.mean()) for k,v in estimates.items()
                         if k != "field_mse"}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--protocol", required=True, type=Path)
    commands = parser.add_subparsers(dest="command", required=True)
    pre = commands.add_parser("predict")
    pre.add_argument("--bundle", required=True, type=Path)
    pre.add_argument("--observations", required=True, type=Path)
    pre.add_argument("--out", required=True, type=Path)
    post = commands.add_parser("score")
    post.add_argument("--predictions", required=True, type=Path)
    post.add_argument("--predictions-sha256", required=True)
    post.add_argument("--truth", required=True, type=Path)
    post.add_argument("--out", required=True, type=Path)
    post.add_argument("--development-report", type=Path)
    args = parser.parse_args()
    spec = json.loads(args.protocol.read_text())
    validate_protocol(spec)
    if args.command == "predict":
        keys = ("observed", "field_ids", "sensor_ids", "coordinates", "times")
        result = predict(spec, PortableModel.load(args.bundle),
                         load_fields(args.observations, spec["observations_sha256"], keys))
        result["protocol_sha256"] = np.asarray(sha256(args.protocol))
        with args.out.open("xb") as stream:
            np.savez_compressed(stream, **result)
        print(sha256(args.out))
        return
    if spec["role"] == "confirmation":
        if args.development_report is None or sha256(args.development_report) != spec["development_report_sha256"]:
            raise ValueError("The frozen development gate report is required")
        previous = json.loads(args.development_report.read_text())
        if previous["role"] != "development" or not previous["point"]["point_gate_passed"]:
            raise ValueError("Development point gate did not pass")
        if previous["field_ids"] != spec["development_field_ids"] or previous["model_sha256"] != spec["model_sha256"]:
            raise ValueError("Development identities or frozen model differ")
    keys = ("field_ids", "spectral", "baseline", "sigma", "withheld_sensor_ids", "protocol_sha256")
    prediction = load_fields(args.predictions, args.predictions_sha256, keys)
    if prediction.pop("protocol_sha256").item() != sha256(args.protocol):
        raise ValueError("Prediction protocol differs")
    truth = load_fields(args.truth, spec["truth_sha256"], ("field_ids", "withheld_sensor_ids", "withheld"))
    result = score(spec, prediction, truth)
    result.update(protocol_sha256=sha256(args.protocol), predictions_sha256=args.predictions_sha256,
                  model_sha256=spec["model_sha256"], field_ids=spec["field_ids"])
    save_new(args.out, result)


if __name__ == "__main__":
    main()
