"""Run the fixed, retrospective white-noise comparison using one named archive input."""
import argparse
import hashlib
from pathlib import Path

import h5py
import numpy as np

from windvision.baselines import idw_weights, observed_profile_idw
from windvision.noise import SpectralMoments, predicted_noise_rms
from windvision.portable import PortableModel
from windvision.provenance import catalog, save_new, verify

SEEDS = (7302,7304,7305)
LEVELS = (0,.1,.5,1.)


def run(archive,bundle):
    meta = verify(archive,("wind512",))["wind512"]
    spec = catalog()
    model = PortableModel.load(bundle)
    frozen = model.predictor
    o,m = frozen.observed,frozen.withheld
    order = np.random.default_rng(540055).permutation(512)
    dev,train = order[:64],order[64:]
    with h5py.File(archive/meta["source_path"],"r") as h:
        ids=h["original_training_indices"][:]
        if (len(np.unique(ids))!=512 or not np.array_equal(ids,spec["inputs"]["wind512"]["parent_id_map"])
                or not np.array_equal(o,spec["split"]["observed_sensor_ids"])
                or not np.array_equal(h["x_grid"][:],model.xyz)
                or not np.array_equal(h["t_grid"][:],model.times)):
            raise ValueError("Unexpected historical identities or geometry")
        fields = np.stack([h[f"wind_samples/{i}/v1"][:] for i in train])
        moments = SpectralMoments.fit(frozen,fields)
        flat = fields.transpose(1,0,2).reshape(len(frozen.profile),-1).astype(float)
        mean=flat.mean(1)
        centered=flat-mean[:,None]
        spatial=np.einsum("it,jt->ij",centered,centered,optimize=True)/centered.shape[1]
        oo,mo=spatial[np.ix_(o,o)],spatial[np.ix_(m,o)]
        w=np.linalg.solve(oo+(.02*oo.diagonal().mean())*np.eye(len(o)),mo.T).T
        del fields,flat,centered
        # Fit every allowed candidate before materializing development targets.
        operators = {sd:moments.solve(sd) for sd in LEVELS}
        dev_fields = np.stack([h[f"wind_samples/{i}/v1"][:] for i in dev])
    clean,truth=dev_fields[:,o].astype(float),dev_fields[:,m].astype(float)
    weights=idw_weights(model.xyz,o,m)
    bootstrap=np.random.default_rng(7331).integers(0,len(dev),(5000,len(dev)))
    gauss={seed:np.random.default_rng(seed).standard_normal(clean.shape) for seed in SEEDS}
    hermitian=np.max(np.abs(moments.observed_covariance-moments.observed_covariance.swapaxes(1,2).conj()))
    if hermitian>1e-12:
        raise ValueError("Non-Hermitian training covariance")
    records={}
    for sd,(model_sd,a) in operators.items():
        solutions = {
            "frozen_spectral":frozen.predict,
            "zero_noise_refit":operators[0][0].predict,
            "spatial_ridge":lambda x:mean[m,None]+np.einsum("ij,bjt->bit",w,x-mean[o,None]),
            "profile_idw":lambda x:observed_profile_idw(x,model.xyz,o,m,weights),
            "noise_aware":model_sd.predict,
        }
        case={"ridge_plus_noise_condition":np.linalg.cond(a).tolist(),"methods":{}}
        for name,predict in solutions.items():
            pred0=predict(clean)
            predictions=np.stack([predict(clean+sd*gauss[seed]) for seed in SEEDS])
            error = predictions-truth
            seed_mse=(error**2).mean((2,3))
            field_mse = seed_mse.mean(0)
            case["methods"][name]={"rmse_mps":float(np.sqrt(field_mse.mean())),
                                   "mae_mps":float(np.abs(error).mean()),
                                   "seed_rmse_mps":np.sqrt(seed_mse.mean(1)).tolist(),
                                   "seed_mae_mps":np.abs(error).mean((1,2,3)).tolist(),
                                   "field_mse_mps2":field_mse.tolist(),
                                   "sensor_rmse_mps":np.sqrt((error**2).mean((0,1,3))).tolist(),
                                   "empirical_noise_rms_mps":float(np.sqrt(np.mean((predictions-pred0)**2)))}
        for name,p in (("frozen_spectral",frozen),("noise_aware",model_sd),
                       ("zero_noise_refit",operators[0][0])):
            v=case["methods"][name]
            v["gain_frobenius"]=np.linalg.norm(p.transfer,axis=(1,2)).tolist()
            v["predicted_noise_rms_mps"]=predicted_noise_rms(p.transfer,p.n_time,sd)
            if sd==0 and v["predicted_noise_rms_mps"]!=0:
                raise AssertionError("Zero-noise prediction perturbation must vanish")
        new=np.asarray(case["methods"]["noise_aware"]["field_mse_mps2"])
        case["paired_improvement_mps"]={}
        for comparator in solutions:
            if comparator=="noise_aware":
                continue
            other=np.asarray(case["methods"][comparator]["field_mse_mps2"])
            delta=np.sqrt(other[bootstrap].mean(1))-np.sqrt(new[bootstrap].mean(1))
            case["paired_improvement_mps"][comparator]={"pooled":float(np.sqrt(other.mean())-np.sqrt(new.mean())),
                                                      "ci95":np.quantile(delta,[.025,.975]).tolist()}
        records[str(sd)]=case
    return {"role":"retrospective exposed development; point predictions only","source_sha256":meta["sha256"],
            "bundle_sha256":model.model_sha256,"train_fields":len(train),"development_fields":len(dev),
            "seeds":SEEDS,"levels_mps":LEVELS,"n_time":frozen.n_time,
            "sensor_ids":m.tolist(),"training_covariance_hermitian_error":float(hermitian),
            "unregularized_covariance_condition":[min(float(x),1e300) for x in np.linalg.cond(moments.observed_covariance)],
            "results":records,
            "registered_acceptance":all(records[str(s)]["paired_improvement_mps"]["frozen_spectral"]["ci95"][0]>0 for s in (.5,1.0))}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Choose a new output")
    report=run(args.archive,args.bundle)
    report["protocol_sha256"]=hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    report["source_code_sha256"]=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    save_new(args.out,report)


if __name__=="__main__":
    main()
