"""Independent registered synthetic Gaussian validation, using no wind files."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from math import erf

HERE=Path(__file__).resolve().parent
N=64
SIGMA=.5
grid=np.array([(x,z) for x in range(0,50,10) for z in range(0,50,10)])
o=np.flatnonzero((grid[:,0]==0)|(grid[:,0]==40))
m=np.setdiff1d(np.arange(len(grid)),o)
bin_weight=np.r_[1,np.full(31,2),1]


def covariances():
    distance=np.linalg.norm(grid[:,None]-grid[None,:],axis=2)
    k=np.arange(33)
    base=np.exp(-distance/22)
    alternate=np.exp(-distance/7)
    a=np.where(k<8,.15,.75)[:,None,None]
    f=1/(1+(k/5)**2)
    return f[:,None,None]*base, f[:,None,None]*((1-a)*base+a*alternate)


def generate(cov,count,seed):
    rng=np.random.default_rng(seed)
    z=(rng.standard_normal((33,count,25))+1j*rng.standard_normal((33,count,25)))/np.sqrt(2)
    z[[0,-1]]=rng.standard_normal((2,count,25))
    out=np.linalg.cholesky(cov)[:,None,:,:]@z[:,:,:,None]
    return np.fft.irfft(out[...,0].transpose(1,2,0),n=N,norm="ortho")


def noisy(fields,seed):
    x=fields[:,o]
    return x+SIGMA*np.random.default_rng(seed+10).standard_normal(x.shape)


def fit(s,mean,ridge):
    oo=s[:,o[:,None],o]
    mo=s[:,m[:,None],o]
    mm=s[:,m[:,None],m]
    noise=oo+SIGMA**2*np.eye(len(o))
    reg=ridge*oo.diagonal(axis1=1,axis2=2).real.mean(1)
    w=np.linalg.solve(noise+reg[:,None,None]*np.eye(len(o)),mo.swapaxes(1,2).conj()).swapaxes(1,2).conj()
    z=w@mo.swapaxes(1,2).conj()
    q=mm-z-z.swapaxes(1,2).conj()+w@noise@w.swapaxes(1,2).conj()
    assert np.linalg.eigvalsh((q+q.swapaxes(1,2).conj())/2).min()>-1e-10
    spread=np.sqrt(np.einsum("f,fj->j",bin_weight,q.diagonal(axis1=1,axis2=2).real)/N)[None,:,None]

    def predict(x):
        centered=np.fft.rfft(x,norm="ortho",axis=2).swapaxes(1,2)-mean[:,o]
        y=mean[:,m]+np.einsum("fmo,bfo->bfm",w,centered)
        pred=np.fft.irfft(y.swapaxes(1,2),n=N,norm="ortho")
        assert np.isfinite(pred).all()
        return pred,spread
    return predict


def score(y,m,s):
    e=np.abs(y-m)
    z=e/s
    cdf2=np.vectorize(erf,otypes=[float])(z/np.sqrt(2))
    crps=s*(z*cdf2+np.sqrt(2/np.pi)*np.exp(-z*z/2)-1/np.sqrt(np.pi))
    wis=.5*e
    for alpha,q in [(0.5,.674489750196),(0.2,1.281551565545),(.1,1.644853626951),(.05,1.959963984540)]:
        a=q*s
        wis+=alpha*a+np.maximum(e-a,0)
    return {"rmse_mps":float(np.sqrt((e**2).mean())),"coverage90":float((z<=1.644853626951).mean()),
            "width90_mps":float(np.broadcast_to(2*1.644853626951*s,e.shape).mean()),
            "crps_mps":float(crps.mean()),"wis_mps":float(wis.mean()/4.5),
            "field_mse":(e**2).mean((1,2)).tolist()}


def main(out):
    s,mis=covariances()
    training=generate(s,192,89201)
    ft=np.fft.rfft(training,norm="ortho",axis=2).transpose(2,0,1)
    mu=ft.mean(1)
    ft-=mu[:,None]
    empirical=ft.swapaxes(1,2)@ft.conj()/191
    pool=np.einsum("f,fij->ij",bin_weight,empirical.real)/N
    shape=empirical.trace(axis1=1,axis2=2).real/np.trace(pool)
    comparators={"learned_spectral":fit(empirical,mu,.02),"learned_separable_kriging":fit(shape[:,None,None]*pool,mu,.02)}
    reference=fit(s,np.zeros_like(mu),0)
    dev=generate(s,32,89202)
    dev_x=noisy(dev,89202)
    dev_y=dev[:,m]
    dev_oracle=score(dev_y,*reference(dev_x))
    assert .84<=dev_oracle["coverage90"]<=.96
    scales={}
    for name,predict in comparators.items():
        mean,spread=predict(dev_x)
        scales[name]=float(np.sqrt(np.mean(((dev_y-mean)/spread)**2)))
    result={}
    for label,cov,seed,bseed,oracle in (("matched",s,89203,89331,reference),
                                        ("mismatch",mis,89204,89332,fit(mis,np.zeros_like(mu),0))):
        final=generate(cov,96,seed)
        x,y=noisy(final,seed),final[:,m]
        row={"oracle":score(y,*oracle(x))}
        for name,predict in comparators.items():
            mean,spread=predict(x)
            row[name]={"raw":score(y,mean,spread),"development_calibrated":score(y,mean,spread*scales[name])}
        a=np.array(row["learned_separable_kriging"]["raw"]["field_mse"])
        b=np.array(row["learned_spectral"]["raw"]["field_mse"])
        boot=np.random.default_rng(bseed).integers(len(a),size=(5000,len(a)))
        ds=np.sqrt(a[boot].mean(1))-np.sqrt(b[boot].mean(1))
        row["paired_kriging_minus_spectral_ci95_mps"]=np.quantile(ds,[.025,.975]).tolist()
        result[label]=row
    report={"protocol_sha256":sha256((HERE/"PROTOCOL_SYNTHETIC.md").read_bytes()).hexdigest(),
            "code_sha256":sha256(Path(__file__).read_bytes()).hexdigest(),"development_oracle_coverage90":dev_oracle["coverage90"],
            "development_scales":scales,"results":result}
    with out.open("x") as f:json.dump(report,f,indent=2,allow_nan=False)
    for label,row in result.items():
        print(label,*[(k,round(row[k]["raw"]["rmse_mps"],6),round(row[k]["development_calibrated"]["coverage90"],6))
              for k in comparators],round(row["oracle"]["coverage90"],6),row["paired_kriging_minus_spectral_ci95_mps"])


if __name__=="__main__":
    a=argparse.ArgumentParser(description=__doc__)
    a.add_argument("--out",type=Path,required=True)
    main(a.parse_args().out)
