"""Frozen retrospective baseline and analytically specified Gaussian validation."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import h5py
import numpy as np

from windvision.baselines import idw_weights, observed_profile_idw
from windvision.portable import PortableModel
from windvision.provenance import catalog, save_new, verify


def gaussian():
    real = np.array([[1.,.25,.35],[.25,1.4,-.15],[.35,-.15,1.2]])
    complex_cov = real + 1j*np.array([[0,.17,-.22],[-.17,0,.12],[.22,-.12,0]])
    rows = {}
    for seed, covariance in [(7310,real),(7311,complex_cov)]:
        rng = np.random.default_rng(seed)
        factor = np.linalg.cholesky(covariance)
        w = np.linalg.solve(covariance[:2,:2],covariance[:2,2:]).conj().T
        b = factor[2:] - w @ factor[:2]
        schur = covariance[2:,2:] - w @ covariance[:2,2:]
        theoretical = b @ b.conj().T
        if np.iscomplexobj(covariance):
            normal = (rng.standard_normal((3,100000))+1j*rng.standard_normal((3,100000)))/np.sqrt(2)
            phase = np.exp(1j*rng.uniform(0,2*np.pi,(3,100000)))
        else:
            normal = rng.standard_normal((3,100000))
            phase = np.sqrt(2)*np.cos(rng.uniform(0,2*np.pi,(3,100000)))
        y = np.array([[.2],[-.4]])
        conditional_mean = w @ y
        residual = (b @ normal)[0]
        approximate = (b @ phase)[0]
        s = float(schur[0,0].real)
        cov = ((factor @ normal) @ (factor @ normal).conj().T)/normal.shape[1]
        norm = np.sqrt(np.diag(covariance).real[:,None]*np.diag(covariance).real)
        record = {"conditional_mean_real_imag": [float(conditional_mean[0,0].real),float(conditional_mean[0,0].imag)],
                  "residual_variance":s,"identity_error":float(np.max(np.abs(schur-theoretical))),
                  "standardized_covariance_error":float(np.max(np.abs((cov-covariance)/norm))),
                  "gaussian_variance_ratio":float(np.mean(np.abs(residual)**2)/s),
                  "phase_variance_ratio":float(np.mean(np.abs(approximate)**2)/s),
                  "gaussian_fourth_standardized":float(np.mean(np.abs(residual)**4)/s**2),
                  "phase_fourth_standardized":float(np.mean(np.abs(approximate)**4)/s**2)}
        record["passed"] = (record["identity_error"]<=1e-12 and record["standardized_covariance_error"]<=.02
                           and all(abs(record[k]-1)<=.02 for k in ("gaussian_variance_ratio","phase_variance_ratio")))
        rows["proper_complex" if seed==7311 else "real"] = record
    return {"role":"known analytical Gaussian and moment-matched phase laws on a new three-variable process",
            "draws_per_case":100000,"cases":rows}


def retrospective(root,bundle):
    spec = catalog()
    verified = verify(root,("wind512",))["wind512"]
    split = np.random.default_rng(540055).permutation(512)
    expected = np.asarray(spec["inputs"]["wind512"]["parent_id_map"])
    portable = PortableModel.load(bundle)
    p = portable.predictor
    if not np.array_equal(p.observed,spec["split"]["observed_sensor_ids"]):
        raise ValueError("Portable observed order differs from the frozen split")
    dev,train = split[:64],split[64:]
    with h5py.File(root/verified["source_path"],"r") as h:
        canonical = h["original_training_indices"][:]
        if (not np.array_equal(canonical,expected) or len(np.unique(canonical))!=512
                or not np.array_equal(h["x_grid"][:],portable.xyz)
                or not np.array_equal(h["t_grid"][:],portable.times)):
            raise ValueError("Historical field or geometry provenance mismatch")
        train_fields = np.stack([h[f"wind_samples/{i}/v1"][:] for i in train])
        # All fits, masks, and predictor construction precede reading development tracks.
        train_track = train_fields.transpose(1,0,2).reshape(len(p.profile),-1).astype(np.float64)
        center = train_track.mean(1)
        z = train_track-center[:,None]
        covariance = z @ z.T / z.shape[1]
        del train_track,z,train_fields
        oo = covariance[np.ix_(p.observed,p.observed)]
        mo = covariance[np.ix_(p.withheld,p.observed)]
        gain = np.linalg.solve(oo + .02*np.mean(oo.diagonal())*np.eye(len(oo)),mo.T).T
        weights = idw_weights(portable.xyz,p.observed,p.withheld)
        raw = np.stack([h[f"wind_samples/{i}/v1"][:] for i in dev])
        observed,truth = raw[:,p.observed].astype(float),raw[:,p.withheld].astype(float)
    noise = np.random.default_rng(7302).standard_normal(observed.shape)
    bootstrap = np.random.default_rng(7303).integers(0,len(dev),(5000,len(dev)))
    data = {}
    bins = [(1,7),(7,17),(17,65),(65,129)]
    truth_power = np.abs(np.fft.rfft(truth,norm="ortho"))**2
    for sd in [0,.1,.5,1]:
        x = observed + sd*noise
        predictors = {"frozen_spectral":lambda:p.predict(x),
                      "spatial_ridge":lambda:center[p.withheld,None] + gain @ (x-center[p.observed,None]),
                      "profile_idw":lambda:observed_profile_idw(x,portable.xyz,p.observed,p.withheld,weights)}
        metrics = {}
        for label, predict in predictors.items():
            pred = predict()
            times = []
            for _ in range(9):
                start=perf_counter()
                predict()
                times.append((perf_counter()-start)*1e3)
            err = (pred-truth)
            per_field = (err**2).mean((1,2))
            power = np.abs(np.fft.rfft(err,norm="ortho"))**2
            metrics[label] = {"rmse_mps":float(np.sqrt(per_field.mean())),"mae_mps":float(np.abs(err).mean()),
                              "field_mse":per_field.tolist(),"raw_cpu_ms_64_fields":times,
                              "band_error_to_truth_power": [float(power[...,a:b].sum()/truth_power[...,a:b].sum())
                                                            for a,b in bins]}
            if label=="frozen_spectral":
                sigma = portable.sigma*portable.multiplier
                for mass,zcrit in [(90,1.6448536269514722),(95,1.959963984540054)]:
                    hit = np.abs(err) <= zcrit*sigma[:,None]
                    field,sensor = hit.mean((1,2)),hit.mean((0,2))
                    order = np.argsort(x.std((1,2)),kind="stable")
                    metrics[label][f"coverage{mass}"] = {
                        "pooled":float(field.mean()),"pooled_field_bootstrap_95":np.quantile(field[bootstrap].mean(1),[.025,.975]).tolist(),
                        "field_quantiles_10_50_90":np.quantile(field,[.1,.5,.9]).tolist(),
                        "sensor_quantiles_10_50_90":np.quantile(sensor,[.1,.5,.9]).tolist(),
                        "coverage_by_observed_sd_quartile":[float(field[group].mean()) for group in np.array_split(order,4)],
                        "mean_width_mps":float(2*zcrit*sigma.mean())}
        for label in ("spatial_ridge","profile_idw"):
            a = np.array(metrics[label]["field_mse"])
            b = np.array(metrics["frozen_spectral"]["field_mse"])
            delta=np.sqrt(a[bootstrap].mean(1))-np.sqrt(b[bootstrap].mean(1))
            metrics[label]["paired_rmse_advantage_for_spectral_ci"] = np.quantile(delta,[.025,.975]).tolist()
        data[str(sd)]=metrics
    return {"role":"retrospective exposed development cohort; response to fixed noise levels uses clean targets",
            "data_sha256":verified["sha256"],"portable_sha256":portable.model_sha256,
            "fields_fit":448,"fields_scored":64,"noise_sd_unit":"m/s", "ridge_fraction":.02,
            "train_parent_ids_sha256":hashlib.sha256(canonical[train].astype("<i8").tobytes()).hexdigest(),
            "evaluation_parent_ids_sha256":hashlib.sha256(canonical[dev].astype("<i8").tobytes()).hexdigest(),
            "bands_half_open_fft_bins":bins,"results":data}


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("study",choices=("gaussian","retrospective"))
    p.add_argument("--protocol", type=Path,required=True)
    p.add_argument("--diagnostics-protocol",type=Path)
    p.add_argument("--archive",type=Path)
    p.add_argument("--bundle",type=Path)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():
        p.error("Choose a fresh output file")
    if args.study=="retrospective" and not all((args.archive,args.bundle,args.diagnostics_protocol)):
        p.error("Retrospective analysis requires the approved archive, bundle and diagnostics protocol")
    result = gaussian() if args.study=="gaussian" else retrospective(args.archive,args.bundle)
    result["protocol_sha256"]=hashlib.sha256(args.protocol.read_bytes()).hexdigest()
    if args.diagnostics_protocol is not None:
        result["diagnostics_protocol_sha256"]=hashlib.sha256(args.diagnostics_protocol.read_bytes()).hexdigest()
    save_new(args.out,result)
    if args.study=="gaussian" and not all(c["passed"] for c in result["cases"].values()):
        raise SystemExit("One or more analytical gates failed")


if __name__=="__main__":
    main()
