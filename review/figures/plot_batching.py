"""Draw the historical FP32 timing figure from its digest-verified original timing record."""
import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator
import numpy as np

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--record", required=True, type=Path)
parser.add_argument("--output", required=True, type=Path)
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output path.")
root = Path(__file__).resolve().parents[2]
manifest = json.loads((root / "RESEARCH_MANIFEST.json").read_text())
record = manifest["compute_publication_derivatives"]["experiments/performance/stochastic-colab-t4-001.json"]
raw = args.record.read_bytes()
if hashlib.sha256(raw).hexdigest() not in (record["public_sha256"], record["source_sha256"]):
    parser.error("Timing file differs from the registered public and historical records.")
perf = json.loads(raw)["results"]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":8.6,"axes.titlesize":9.4,
    "axes.labelsize":8.6,"axes.spines.top":False,"axes.spines.right":False,
    "axes.edgecolor":"#56606a","axes.labelcolor":"#202831","axes.titleweight":"bold",
    "legend.fontsize":7.4,"legend.frameon":False,"pdf.fonttype":42,"svg.fonttype":"none"})
blue, orange, green, gray = "#0072B2","#BC4B00","#00785B","#545963"
def panels(titles, width=7.0, height=2.65, ratios=None):
    fig, ax = plt.subplots(1,len(titles),figsize=(width,height),squeeze=False,
                            gridspec_kw={"width_ratios":ratios} if ratios else {},layout="constrained")
    axs=ax.ravel()
    for i,(a,title) in enumerate(zip(axs,titles)):
        a.set_title(f"({chr(97+i)})  {title}",loc="left",pad=8)
        a.tick_params(length=3,pad=3)
    return fig,axs
def errors(a,x,vals,intervals,**style):
    lo,hi=np.array(intervals).T
    a.errorbar(x,vals,yerr=[np.array(vals)-lo,hi-np.array(vals)],ls="none",capsize=3,**style)

gpu,cpu=perf
def rows(device,dtype): return [r for r in device["rows"] if r["precision"]==dtype]
fig,(a,b)=panels(["Synchronized generation latency","T4 member throughput"],height=2.24)
x=np.arange(5)
for dev,key,label,c,m,off in [(cpu,"native_stream_to_host","Host, outputs",gray,"x",-.14),(gpu,"native_stream_to_host","T4, copies",orange,"s",0),(gpu,"native_resident","T4, resident",blue,"o",.14)]:
    data=rows(dev,"float32"); ts=[r["timings"][key] for r in data]
    errors(a,x+off,[t["median_ms"] for t in ts],[(min(t["raw_ms"]),max(t["raw_ms"])) for t in ts],marker=m,color=c,label=label,ms=4)
    if dev is gpu:
        b.plot(x+off,[t["members_per_s"]/1000 for t in ts],marker=m,color=c,label=label,ls="none",ms=5)
        for i,(r,t) in enumerate(zip(data,ts)):
            n=r["batch"]*r["pairs"]*2
            b.vlines(i+off,n/max(t["raw_ms"]),n/min(t["raw_ms"]),color=c,lw=1)
labels=[f'{r["batch"]}/{r["pairs"]}/{r["pair_chunk"]}' for r in rows(gpu,"float32")]
for aa in [a,b]: aa.set(xticks=x,xticklabels=labels,xlabel="Fields / pairs / chunk");aa.tick_params(axis="x",labelsize=7.5)
a.set(ylabel="Latency, ms",yscale="log")
a.yaxis.set_major_locator(FixedLocator([2, 5, 10, 20, 50]))
a.yaxis.set_major_formatter(FuncFormatter(lambda value, _: f"{value:g}"))
a.yaxis.set_minor_locator(NullLocator())
a.legend(loc="upper left",fontsize=7)
b.set(ylabel="Thousands of members/s");b.legend(loc="upper left",fontsize=7)
fig.savefig(args.output, metadata={"CreationDate": None})
