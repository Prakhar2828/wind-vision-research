"""Seven fixed retrospective sensitivity cases with a three-sample covariance baseline."""
from pathlib import Path
import argparse
import numpy as np
import h5py
from point import HERE, load_training, spatial_moments, spatial_predict
from windvision.metrics import paired_pooled_rmse
from windvision.noise import SpectralMoments
from windvision.provenance import sha256, save_new
from windvision.spectral import SpectralPredictor


def spectral_gain(moments, covariance, fraction):
    c = moments.observed_covariance
    ridge = fraction * c.diagonal(axis1=1,axis2=2).real.mean(1) + 1e-8
    a = c + ridge[:,None,None]*np.eye(c.shape[-1]) + covariance/49**2
    w = np.linalg.solve(a, moments.cross_covariance.swapaxes(-1,-2).conj()).swapaxes(-1,-2).conj()
    p=moments.predictor
    return SpectralPredictor(p.observed,p.withheld,p.profile,p.mean_obs,p.mean_missing,w,p.n_time)


def lag_features(x):
    return np.concatenate((x[:,:,:-2],x[:,:,1:-1],x[:,:,2:]),axis=1)


def lag_moments(fields, mean, o, m):
    obs = lag_features(fields[:,o].astype(float) - mean[o,None])
    targets = fields[:,m,1:-1].astype(float) - mean[m,None]
    obs=obs.transpose(1,0,2).reshape(obs.shape[1],-1)
    targets=targets.transpose(1,0,2).reshape(targets.shape[1],-1)
    return (obs@obs.T)/obs.shape[1], (targets@obs.T)/obs.shape[1]


def lag_predict(mean, oo, mo, o, m, covariance, fraction, spatial):
    gain = np.linalg.solve(oo + fraction * oo.diagonal().mean() * np.eye(len(oo))
                           + np.kron(np.eye(3),covariance),mo.T).T

    def predict(x):
        y=spatial(x)
        y[:,:,1:-1]=mean[m,None]+np.einsum("ij,bjt->bit",gain,lag_features(x-mean[o,None]))
        return y

    return predict


def main(archive,out):
    meta,model,_,dev,fields=load_training(archive)
    p=model.predictor
    o,m=p.observed,p.withheld
    moments=SpectralMoments.fit(p,fields)
    mean,oo,mo=spatial_moments(fields,o,m)
    l_oo,l_mo=lag_moments(fields,mean,o,m)
    del fields
    distance=np.linalg.norm(model.xyz[o,None,:]-model.xyz[None,o,:],axis=-1)
    corr=.25*np.exp(-distance/20.)
    iso=.25*np.eye(len(o))
    noise_factors={"iid":np.linalg.cholesky(iso),"correlated":np.linalg.cholesky(corr)}
    cases = [(f"iid_sd_{sd:g}","iid",sd**2*np.eye(len(o)),.02) for sd in (.25,.5,1.)]
    cases += [(f"iid_ridge_{frac:g}","iid",iso,frac) for frac in (.005,.08)]
    cases += [("correlated_known","correlated",corr,.02),("correlated_iid_assumption","correlated",iso,.02)]
    operators={}
    for name,condition,c,r in cases:
        sp=spatial_predict(mean,oo,mo,o,m,c,r)
        operators[name] = (condition,{"spectral":spectral_gain(moments,c,r).predict,"spatial":sp,
                                      "three_lag":lag_predict(mean,l_oo,l_mo,o,m,c,r,sp)})
    with h5py.File(archive/meta["source_path"],"r") as h:
        values=np.stack([h[f"wind_samples/{i}/v1"][:] for i in dev]).astype(float)
    clean,truth=values[:,o],values[:,m]
    seeds=(8801,8802)
    noisy={kind:[clean+np.einsum("ij,bjt->bit",chol,np.random.default_rng(seed).standard_normal(clean.shape))
                 for seed in seeds] for kind,chol in noise_factors.items()}
    results={}
    for name,(condition,ops) in operators.items():
        row={}
        for method,predict in ops.items():
            err=np.stack([predict(x)-truth for x in noisy[condition]])
            if not np.isfinite(err).all(): raise ValueError("Nonfinite error")
            mse=(err**2).mean((0,2,3))
            row[method]={"field_mse":mse.tolist(),"rmse_mps":float(np.sqrt(mse.mean())),
                         "mae_mps":float(np.abs(err).mean())}
        row["paired_spectral_advantage"]={k:{key:value for key,value in paired_pooled_rmse(
                row[k]["field_mse"],row["spectral"]["field_mse"],seed=8831).items()
                if key!="point_gate_passed"} for k in ("spatial","three_lag")}
        results[name]=row
    save_new(out,{"protocol_sha256":sha256(HERE/"PROTOCOL_ROBUSTNESS.md"),"code_sha256":sha256(Path(__file__)),
                  "seeds":seeds,"fields":64,"results":results})
    for name,r in results.items():
        print(name,*(round(r[k]["rmse_mps"],5) for k in ("spectral","spatial","three_lag")),
              r["paired_spectral_advantage"]["three_lag"]["paired_95pct_ci_mps"])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args=p.parse_args()
    if args.out.exists():p.error("Choose a new append-only results path")
    main(args.archive,args.out)
