"""Run the registered equal-noise five-way comparison without modifying v6."""
import argparse
from pathlib import Path
import json

import h5py
import numpy as np

from windvision.baselines import idw_weights, observed_profile_idw
from windvision.metrics import paired_pooled_rmse
from windvision.noise import SpectralMoments
from windvision.portable import PortableModel
from windvision.provenance import catalog, save_new, sha256, verify

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
V6 = ROOT / "release/windvision-reviewed-internal-v6"
POINT = "experiments/phase-a/noise-aware-retrospective-001.json"
CAL = "evidence/calibration-20261207-153216"
LEVELS = (0, 0.1, 0.5, 1.0)


def record(relative):
    manifest = json.loads((V6 / "release_manifest.json").read_text())["files"]
    path = V6 / relative
    if sha256(path) != manifest[relative]["sha256"]:
        raise ValueError(f"V6 evidence differs from manifest: {relative}")
    return json.loads(path.read_text())


def load_training(archive):
    meta = verify(archive, ("wind512",))["wind512"]
    model = PortableModel.load(V6 / "model")
    o, m = model.predictor.observed, model.predictor.withheld
    spec = catalog()
    order = np.random.default_rng(540055).permutation(512)
    dev, fit = order[:64], order[64:]
    with h5py.File(archive / meta["source_path"], "r") as h:
        ids = h["original_training_indices"][:]
        if (len(np.unique(ids)) != 512 or not np.array_equal(ids, spec["inputs"]["wind512"]["parent_id_map"])
                or not np.array_equal(o, spec["split"]["observed_sensor_ids"])
                or not np.array_equal(h["x_grid"][:], model.xyz)
                or not np.array_equal(h["t_grid"][:], model.times)):
            raise ValueError("Historical split or geometry mismatch")
        fields = np.stack([h[f"wind_samples/{i}/v1"][:] for i in fit])
    return meta, model, ids, dev, fields


def spatial_moments(fields, o, m):
    flat = fields.transpose(1, 0, 2).reshape(fields.shape[1], -1).astype(np.float64)
    mean = flat.mean(1)
    flat -= mean[:, None]
    cov = np.einsum("it,jt->ij", flat, flat, optimize=True) / flat.shape[1]
    return mean, cov[np.ix_(o,o)], cov[np.ix_(m,o)]


def spatial_predict(mean, oo, mo, o, m, noise_variance, ridge_fraction=0.02):
    gain = np.linalg.solve(oo + ridge_fraction * oo.diagonal().mean() * np.eye(len(o)) + noise_variance, mo.T).T
    if not np.isfinite(gain).all():
        raise ValueError("Nonfinite spatial gain")

    def predict(x):
        return mean[m,None] + np.einsum("ij,bjt->bit", gain, x - mean[o,None])

    return predict


def calibration(model, historical_ids):
    conf = record(CAL + "/calibration_config.json")
    known = record(CAL + "/calibration_summary.json")
    work = ROOT / "experiments/phase-a/calibration-20261207-153216"
    observed, reference = work/"frozen_predictions.npz", work/"calibration_field_data.npz"
    if not observed.is_file() or not reference.is_file():
        return None
    if sha256(observed) != known["prediction_sha256"] or sha256(reference) != known["field_data_sha256"]:
        raise ValueError("Calibration fixture digest mismatch")
    with np.load(observed, allow_pickle=False) as o, np.load(reference, allow_pickle=False) as r:
        ids = o["calibration_parent_ids"]
        if (not np.array_equal(ids, r["calibration_parent_ids"])
                or not np.array_equal(ids, conf["calibration_parent_ids"])
                or len(np.unique(ids)) != 256 or np.intersect1d(ids, historical_ids).size
                or not np.array_equal(o["observed_sensor_ids"], model.predictor.observed)
                or not np.array_equal(o["withheld_sensor_ids"], model.predictor.withheld)):
            raise ValueError("Calibration identity/mask mismatch")
        clean, truth = o["observed_tracks"], r["withheld_truth"]
        if clean.shape != (256,40,256) or truth.shape != (256,60,256):
            raise ValueError("Calibration fixture shape mismatch")
        return clean, truth


def score(operators, clean, truth, seeds, bootstrap_seed):
    records = {}
    for sd, predictors in operators.items():
        errors = {name: [] for name in predictors}
        for seed in seeds:
            x = clean + sd * np.random.default_rng(seed).standard_normal(clean.shape)
            for name, predictor in predictors.items():
                err = predictor(x) - truth
                if not np.isfinite(err).all():
                    raise ValueError("Nonfinite prediction")
                errors[name].append(np.stack(((err**2).mean((1,2)), np.abs(err).mean((1,2)))))
        methods = {}
        for name, metrics in errors.items():
            mse, mae = np.moveaxis(metrics,1,0)
            methods[name] = {"rmse_mps":float(np.sqrt(mse.mean())), "mae_mps":float(mae.mean()),
                             "seed_rmse_mps":np.sqrt(mse.mean(1)).tolist(),
                             "field_mse_mps2":mse.mean(0).tolist(),"field_mae_mps":mae.mean(0).tolist()}
        if sd == 0 and methods["spatial_ridge"] != methods["noise_aware_spatial"]:
            raise ValueError("Zero-noise spatial parity failed")
        spectral=methods["noise_aware"]["field_mse_mps2"]
        records[str(sd)]={"methods":methods,"spectral_advantage":{
            name:paired_pooled_rmse(value["field_mse_mps2"],spectral,samples=5000,seed=bootstrap_seed)
            for name,value in methods.items() if name!="noise_aware"}}
    return {"fields":len(clean),"noise_seeds":seeds,"bootstrap_seed":bootstrap_seed,"levels":records}


def main(archive, out):
    protocol = HERE / "PROTOCOL_POINT.md"
    if sha256(protocol) != "fedfd0c6cafc0bf42d8ef68ac21397b34be0bc51fdcddd0c4605b74600ca3cd7":
        raise ValueError("Protocol has changed")
    meta, model, ids, dev, fields = load_training(archive)
    o, m = model.predictor.observed, model.predictor.withheld
    moments = SpectralMoments.fit(model.predictor, fields)
    mean, oo, mo = spatial_moments(fields, o, m)
    weights = idw_weights(model.xyz, o, m)
    base = {"profile_idw":lambda x:observed_profile_idw(x,model.xyz,o,m,weights),
            "spatial_ridge":spatial_predict(mean,oo,mo,o,m,0),
            "frozen_spectral":model.predictor.predict}
    operators = {sd:{**base, "noise_aware_spatial":spatial_predict(mean,oo,mo,o,m,sd**2*np.eye(len(o))),
                     "noise_aware":moments.solve(sd)[0].predict} for sd in LEVELS}
    del fields
    with h5py.File(archive / meta["source_path"],"r") as h:
        targets=np.stack([h[f"wind_samples/{i}/v1"][:] for i in dev]).astype(np.float64)
    measured=score(operators,targets[:,o],targets[:,m],(7302,7304,7305),7331)
    original=record(POINT)["results"]
    parity=max(abs(measured["levels"][k]["methods"][name]["rmse_mps"]-original[k]["methods"][name]["rmse_mps"])
               for k in original for name in (*base,"noise_aware"))
    if parity>1e-7:
        raise ValueError(f"Original RMSE parity failed: {parity}")
    answer={"protocol_sha256":sha256(protocol),"source_code_sha256":sha256(Path(__file__)),
            "wind512_sha256":meta["sha256"],"model_sha256":model.model_sha256,
            "v6_rmse_parity_max_abs_mps":parity,"development":measured}
    fixture=calibration(model,ids)
    answer["additional_exposed_cohort"]=score(operators,*fixture,(875301,875302,875303),875331) if fixture else None
    save_new(out,answer)
    for role in ("development","additional_exposed_cohort"):
        if answer[role] is None:
            print(role,"blocked: no local calibration artifact")
            continue
        for sd,r in answer[role]["levels"].items():
            paired=r["spectral_advantage"]["noise_aware_spatial"]
            print(role,sd,*(round(r["methods"][n]["rmse_mps"],6) for n in
                            ("profile_idw","spatial_ridge","noise_aware_spatial","frozen_spectral","noise_aware")),
                  paired)


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists(): p.error("Choose a new append-only results path")
    main(args.archive,args.out)
