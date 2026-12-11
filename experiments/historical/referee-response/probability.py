"""Cross-fitted calibration, innovation comparison and compatible noisy Gaussian control."""
import argparse
import importlib.util
from pathlib import Path
import numpy as np
from point import HERE, ROOT, load_training, calibration, record
from windvision.metrics import probabilistic_scores, gaussian_crps, paired_improvement
from windvision.provenance import sha256, save_new

spec = importlib.util.spec_from_file_location("fidelity", ROOT/"experiments/phase-a/evaluate_joint_fidelity.py")
fidelity = importlib.util.module_from_spec(spec)
spec.loader.exec_module(fidelity)


def gaussian_covariance(fields, o, m, n_time, noise, fraction):
    ft=np.fft.rfft(fields.astype(float),axis=2,norm="ortho").transpose(2,0,1)
    mean=ft.mean(1)
    ft-=mean[:,None]
    s=ft.swapaxes(1,2)@ft.conj()/(len(fields)-1)
    oo=s[:,o[:,None],o]
    mo=s[:,m[:,None],o]
    mm=s[:,m[:,None],m]
    noisy=oo+noise**2*np.eye(len(o))
    reg=fraction*(oo.diagonal(axis1=1,axis2=2).real.mean(1))+ (1e-8*49**2 if fraction else 0)
    w=np.linalg.solve(noisy+reg[:,None,None]*np.eye(len(o)),mo.swapaxes(1,2).conj()).swapaxes(1,2).conj()
    z=w@mo.swapaxes(1,2).conj()
    q=mm-z-z.swapaxes(1,2).conj()+w@noisy@w.swapaxes(1,2).conj()
    q=(q+q.swapaxes(1,2).conj())/2
    assert np.max(np.abs(q[[0,-1]].imag))==0
    vals,u=np.linalg.eigh(q)
    assert np.all(vals[:,0]>=-np.maximum(1e-9,1e-12*np.max(np.abs(vals),axis=1)))
    component=u*np.sqrt(np.maximum(vals,0))[:,None,:]
    sig=np.sqrt((np.sum(q[[0,-1]].diagonal(axis1=1,axis2=2).real,axis=0)
                 +2*np.sum(q[1:-1].diagonal(axis1=1,axis2=2).real,axis=0))/n_time)
    return mean,w,component,sig,float(vals.min())


def draws(interior, dc, nyq, kind, index, field, n):
    rng=np.random.default_rng([88540,index,field])
    paired=kind!="iid"
    pairs=8 if paired else 16
    shape=(len(interior),pairs,interior.shape[2])
    dc_shape=(pairs,dc.shape[1])
    if kind=="phase":
        z=np.exp(1j*rng.uniform(0,2*np.pi,shape))
        real=np.sqrt(2)*np.cos(rng.uniform(0,2*np.pi,dc_shape))
    else:
        z=(rng.standard_normal(shape)+1j*rng.standard_normal(shape))/np.sqrt(2)
        real=rng.standard_normal(dc_shape)
    ft=np.zeros((pairs,dc.shape[0],len(interior)+2),dtype=np.complex128)
    ft[:,:,1:-1]=np.einsum("fmr,fpr->pmf",interior,z)
    ft[:,:,0]=real@dc.real.T
    if nyq is not None:
        ft[:,:,-1]=rng.standard_normal(dc_shape)@nyq.real.T
    out=np.fft.irfft(ft,n=n)
    out*=np.sqrt(n)
    return np.concatenate((out,-out)) if paired else out


def score_fields(target, center, sigma, get_sample, iid):
    output={}
    proxy=probabilistic_scores(target,center,sigma)
    output.update({k:v for k,v in proxy.items() if k in
                   ("field_wis","field_coverage90","field_coverage95","field_width90","field_width95")})
    output["crps_mps"]=gaussian_crps(target,center,sigma).mean((1,2))
    rows=[]
    for i,y in enumerate(target):
        ensemble=get_sample(i)+center[i]
        assert np.isfinite(ensemble).all()
        if not iid: assert np.max(np.abs(ensemble.mean(0)-center[i]))<1e-11
        row=fidelity.diagnostics(ensemble,y)
        lo,hi=np.quantile(ensemble,[.05,.95],axis=0)
        row["empirical_interval90_width_mps"]=float((hi-lo).mean())
        row["empirical_interval90_coverage"]=float(((lo<=y)&(hi>=y)).mean())
        flat=(ensemble-y).reshape(len(ensemble),-1)
        diag=(flat**2).mean(1)
        d=np.sqrt(np.maximum(diag[:,None]+diag-2*(flat@flat.T)/flat.shape[1],0))
        np.fill_diagonal(d,0)
        row["ensemble_energy_v_mps"]=float(np.sqrt(diag).mean()-.5*d.mean())
        if iid: row["iid_energy_u_mps"]=float(np.sqrt(diag).mean()-.5*d.sum()/(len(d)*(len(d)-1)))
        rows.append(row)
    output.update({k:[r[k] for r in rows] for k in rows[0]})
    return {k:float(np.mean(v)) for k,v in output.items()}


def provenance(archive, ids, model):
    r=record("experiments/phase-a/cell19-covariance-verified-001.json")
    path=archive/r["path_relative_to_master"]
    assert path.resolve(strict=True)==path and sha256(path)==r["expected_sha256"]
    split=np.random.default_rng(540055).permutation(512)
    with np.load(path,allow_pickle=False) as f:
        train=f["train_indices"]
        assert np.array_equal(np.sort(train),np.sort(split[64:]))
        assert np.array_equal(np.sort(f["development_indices"]),np.sort(split[:64]))
        a=f["covariance_sqrt_factors"].astype(np.complex128)
        assert np.array_equal(f["xyz"],model.xyz.astype(f["xyz"].dtype)) and np.array_equal(f["t_grid"],model.times.astype(f["t_grid"].dtype))
    ranks=np.linalg.matrix_rank(a,tol=1e-10*np.linalg.norm(a,axis=(1,2)))
    conf=record("evidence/calibration-20261207-153216/calibration_config.json")
    overlap=np.intersect1d(ids[train],conf["calibration_parent_ids"]).size
    assert overlap==0
    return {"joint_factor_shape":list(a.shape),"rank_threshold":"1e-10 times Frobenius norm per bin",
            "rank_range_archived": [int(ranks.min()),int(ranks.max())],"fit_parent_count":len(train),
            "fit_calibration_parent_overlap":int(overlap),"cell19_sha256":r["expected_sha256"],
            "lineage":record("experiments/phase-a/cell19-to-cell23-lineage-001.json")}


def main(archive,out):
    _,model,ids,_,train=load_training(archive)
    p=model.predictor
    o,m=p.observed,p.withheld
    lineage=provenance(archive,ids,model)
    fits=[gaussian_covariance(train,o,m,p.n_time,.5,f) for f in (0,.02)]
    del train
    clean,truth=calibration(model,ids)
    center=p.predict(clean)
    sigma=model.sigma[None,:,None]
    folds=np.random.default_rng(88520).permutation(len(clean)).reshape(2,-1)
    scales=np.empty((len(clean),1,1))
    fold_values=[]
    for f,other in (folds,folds[::-1]):
        value=float(np.sqrt(np.mean(((truth[other]-center[other])/sigma)**2)))
        scales[f]=value
        fold_values.append(value)
    calibration_records={}
    for title,scale in [("raw",1),("cross_fit",scales),("v6_in_cohort",model.multiplier)]:
        spread=sigma*scale
        row=probabilistic_scores(truth,center,spread)
        row["crps_mps"]=gaussian_crps(truth,center,spread).mean((1,2))
        calibration_records[title]=row
    paired={metric:paired_improvement(calibration_records["raw"][metric],calibration_records["cross_fit"][metric],
                seed=88531) for metric in ("field_wis","crps_mps")}
    calibrated={name:{k:float(v.mean()) for k,v in vals.items()} for name,vals in calibration_records.items()}
    scores={}
    for i,kind in enumerate(("phase","iid","antithetic_gaussian")):
        scores[f"clean_{kind}"]=score_fields(truth,center,sigma,
                    lambda idx:draws(model.interior,model.dc,None,kind,i,idx,p.n_time),kind=="iid")
    noisy=clean+.5*np.random.default_rng(88550).standard_normal(clean.shape)
    sampled=np.fft.rfft(noisy,axis=2,norm="ortho").swapaxes(1,2)
    for i,(mean,w,factor,spread,eigmin) in enumerate(fits,3):
        ft=mean[:,m]+np.einsum("fmo,bfo->bfm",w,sampled-mean[:,o])
        prediction=np.fft.irfft(ft.swapaxes(1,2),n=p.n_time,norm="ortho")
        label="noisy_gaussian_reference" if i==3 else "noisy_regularized_gaussian"
        scores[label]=score_fields(truth,prediction,spread[None,:,None],
                    lambda idx:draws(factor[1:-1],factor[0],factor[-1],"iid",i,idx,p.n_time),True)
        scores[label]["minimum_covariance_eigenvalue"]=eigmin
    save_new(out,{"protocol_sha256":sha256(HERE/"PROTOCOL_PROBABILITY.md"),"code_sha256":sha256(Path(__file__)),
                  "lineage":lineage,"fold_multipliers":fold_values,"calibration":calibrated,
                  "paired_calibration":paired,"ensemble_scores":scores})
    for title,s in scores.items():
        print(title,*(round(s[x],6) for x in ("field_wis","crps_mps","ensemble_energy_v_mps",
              "acf_lag_24_mae","high_f65_128_power_ratio")))
    print("Calibration",fold_values,paired)


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--archive",type=Path,required=True)
    a.add_argument("--out",type=Path,required=True)
    args=a.parse_args()
    if args.out.exists():a.error("Choose a new append-only results path")
    main(args.archive,args.out)
