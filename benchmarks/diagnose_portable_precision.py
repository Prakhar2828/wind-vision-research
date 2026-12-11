"""Reproduce and isolate the v4 portable common-innovation precision gate."""
import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from windvision.portable import PortableModel
from windvision.spectral import ensemble
from windvision.stochastic import TorchReconstructor


def contract(config, scale, observations, phases, dc, *, center64=False):
    a = torch.from_numpy(observations)
    p = config.profile[config.obs, None]
    x = ((a - config.original_observed_profile) / 49).to(config.real) if center64 else (a.to(config.real) - p) / 49
    xf = torch.fft.rfft(x, norm="ortho").transpose(1, 2)
    z = xf - config.mean_obs
    yf = config.mean_missing + torch.einsum("fmo,bfo->bfm", config.transfer, z)
    y = torch.fft.irfft(yf.transpose(1, 2), n=config.n_time, norm="ortho") * 49 + config.profile[config.hid, None]
    phi = torch.from_numpy(phases).to(config.interior.dtype)
    q = torch.einsum("fmr,bpfr->bpmf", config.interior, phi)
    dc_product = torch.from_numpy(dc).to(config.real) @ config.dc.T
    return {"normalized": x, "rfft": xf, "centered": z, "mean_spectrum": yf,
            "mean_mps": y, "residual_spectrum": q, "residual_dc": dc_product,
            "variance_mps2": (config.sigma * scale).square()}


def errors(a, b):
    a, b = np.asarray(a), np.asarray(b)
    d = np.abs(a-b)
    idx = np.unravel_index(d.argmax(), d.shape)
    return {"max_abs": float(d[idx]), "quantiles_abs": np.quantile(d, [.5, .95, .99, .999]).tolist(),
            "max_relative_floor_1e-8": float((d/np.maximum(np.abs(b), 1e-8)).max()),
            "index": [int(i) for i in idx]}


def run(model, seed, stream, fields, sd, repeats, calibrated):
    p = model.predictor
    observed = np.random.default_rng(seed).normal(12, sd, (fields, len(p.observed), p.n_time))
    rng = np.random.default_rng(stream)
    pair_count = 3
    f, _, rank = model.interior.shape
    phase, dc, ref = [], [], []
    for field in observed:
        s = int(rng.integers(1 << 31))
        g = np.random.default_rng(s)
        phase.append(np.exp(1j*g.uniform(0, 2*np.pi, (f,pair_count,rank))).transpose(1,0,2))
        dc.append(np.sqrt(2)*np.cos(g.uniform(0,2*np.pi,(pair_count,rank))))
        ref.append(ensemble(p,field,model.interior,model.dc,np.zeros(len(p.withheld)),
                            np.random.default_rng(s),pair_count))
    phase, dc, ref = np.stack(phase), np.stack(dc), np.stack(ref)
    expected_mean = p.predict(observed)
    scale = model.multiplier if calibrated else 1.0
    ref[:, :, p.withheld] = expected_mean[:, None] + scale * (
        ref[:, :, p.withheld] - expected_mean[:, None])
    fp64 = TorchReconstructor.from_portable(model)
    fp32 = TorchReconstructor.from_portable(model, precision="float32")
    fp32.original_observed_profile = torch.as_tensor(p.profile[p.observed, None], dtype=torch.float64)
    mixed = TorchReconstructor.from_portable(model, precision="float32", mean_precision="float64")
    f64 = contract(fp64,scale,observed,phase,dc)
    all_stages = {}
    for name, cfg, center in [("fp32",fp32,False),("center64",fp32,True)]:
        stages = contract(cfg,scale,observed,phase,dc,center64=center)
        all_stages[name] = {key:errors(stages[key], value) for key,value in f64.items()}
        for stage, axis in (("mean_spectrum",1),("residual_spectrum",3)):
            d = np.abs(stages[stage].numpy()-f64[stage].numpy())
            other = tuple(i for i in range(d.ndim) if i != axis)
            per_bin = d.max(axis=other)
            all_stages[name][stage]["max_error_by_frequency"] = per_bin.tolist()
    # Stage swaps are diagnostic, not candidates for the acceptance decision.
    stages32 = contract(fp32,scale,observed,phase,dc)
    reference_mean = f64["mean_mps"]
    full_yf = f64["mean_spectrum"]

    def invert(spectrum):
        return torch.fft.irfft(spectrum.transpose(1,2), n=p.n_time, norm="ortho").double()*49+fp64.profile[fp64.hid,None]

    def transfer(w, z, intercept):
        return intercept + torch.einsum("fmo,bfo->bfm",w,z)

    stage_swaps = {
        "only_fp32_rfft_and_centering": invert(transfer(fp64.transfer,stages32["centered"].cdouble(),fp64.mean_missing)),
        "only_fp32_transfer_with_fp64_inputs_rounded": invert(transfer(fp32.transfer,f64["centered"].cfloat(),fp32.mean_missing).cdouble()),
        "only_fp32_inverse_fft_with_fp64_spectrum_rounded": invert(full_yf.cfloat()),
        "only_fp32_buffer_storage_with_fp64_accumulation": invert(transfer(fp32.transfer.cdouble(),f64["rfft"]-fp32.mean_obs.cdouble(),fp32.mean_missing.cdouble())),
    }
    term_abs = torch.einsum("fmo,bfo->bfm",fp64.transfer.abs(),f64["centered"].abs())+fp64.mean_missing.abs()
    cancellation = term_abs / full_yf.abs().clamp_min(1e-12)
    all_stages["stage_swaps"] = {k:errors(v,reference_mean) for k,v in stage_swaps.items()}
    all_stages["transfer_cancellation_ratio"] = np.quantile(cancellation, [.5,.95,.99,1]).tolist()
    innovations = tuple(map(torch.from_numpy,(phase,dc)))
    rows = {}
    for name in ("fp32","center64","mean64","fp64"):
        cfg = {"fp64":fp64,"mean64":mixed}.get(name,fp32)
        tracks = cfg.observations(observed)

        def pipeline():
            if name == "center64":
                mean = tracks.new_empty((fields,len(p.profile),p.n_time))
                mean[:,p.observed] = tracks
                # Center with the original FP64 profile before casting.
                stages = contract(cfg,scale,observed,phase[:,:0],dc[:,:0],center64=True)
                mean[:,p.withheld] = stages["mean_mps"].double()
            else:
                mean = cfg.mean(tracks)
            blocks = list(cfg.blocks(tracks,mean,pair_count,pair_chunk=2,
                                     calibrated=calibrated,innovations=innovations))
            return mean, torch.cat([b[0] for b in blocks]+[b[1] for b in blocks],1)

        mean, members = (x.numpy() for x in pipeline())
        e = errors(members,ref)
        i = e["index"]
        e["above_gate"] = int(np.count_nonzero(np.abs(members-ref) > 2e-5))
        e["counts_by_field"] = (np.abs(members-ref) > 2e-5).sum((1,2,3)).tolist()
        e["counts_by_sensor"] = (np.abs(members-ref) > 2e-5).sum((0,1,3)).tolist()
        e["counts_by_time"] = (np.abs(members-ref) > 2e-5).sum((0,1,2)).tolist()
        e["worst_mean_delta_mps"] = float(mean[i[0],i[2],i[3]]-expected_mean[i[0],np.where(p.withheld==i[2])[0][0],i[3]])
        e["worst_member_delta_mps"] = float(members[tuple(i)]-ref[tuple(i)])
        var = errors(cfg.spread(calibrated=calibrated)[p.withheld].numpy()**2, (model.sigma*scale)**2)
        exact = np.array_equal(members[:,:,p.observed], np.broadcast_to(observed[:,None],members[:,:,p.observed].shape))
        anti = float(np.max(np.abs(members.mean(1)-mean)))
        timings = []
        for _ in range(3):
            pipeline()
        for _ in range(repeats):
            start = perf_counter()
            pipeline()
            timings.append((perf_counter()-start)*1e3)
        rows[name] = {"members":e,"mean":errors(mean[:,p.withheld],expected_mean),
                      "variance":var,"observations_exact":exact,"antithetic_max_mps":anti,
                      "pass":e["max_abs"]<=2e-5 and exact and anti<=2e-12 and np.isfinite(members).all().item(),
                      "pipeline_cpu_raw_ms":timings,
                      "throughput_members_per_s": 6000*fields/np.median(timings)}
    return {"seed":seed,"fields":fields,"observation_sd_mps":sd,"calibrated":calibrated,
            "stages":all_stages,"variants":rows}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--bundle",type=Path,required=True)
    p.add_argument("--protocol",type=Path,required=True)
    p.add_argument("--out",type=Path,required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    model = PortableModel.load(args.bundle)
    cases = [run(model,41,42,2,1,9,False),run(model,141,142,8,1,9,True),
             run(model,241,242,8,3,9,True)]
    with args.out.open("x") as f:
        json.dump({"protocol_sha256":hashlib.sha256(args.protocol.read_bytes()).hexdigest(),
                   "model_sha256":model.model_sha256,"torch":str(torch.__version__),
                   "numpy":np.__version__,"gate_mps":2e-5,"cases":cases},f,indent=2,allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
