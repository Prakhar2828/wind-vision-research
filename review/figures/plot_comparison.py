"""Vector comparison of predeclared paired effects from the frozen JSON records."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import argparse

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--output", type=Path, required=True)
args = parser.parse_args()
if args.output.exists():
    parser.error("Choose a new output path.")
root = Path(__file__).resolve().parents[2]
summary = json.loads((root / "metrics/frozen_summary.json").read_text())
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":9,"pdf.fonttype":42,
    "axes.spines.top":False,"axes.spines.right":False})
fig,axes=plt.subplots(1,2,figsize=(7.0,2.25),layout="constrained")
point=summary["point"]
for ax in axes: ax.axvline(0,ls="--",lw=.8,color="#555555")
colors=["#0072B2","#BC4B00"]
for i,(k,title) in enumerate([("development","Development"),("additional_exposed_cohort","Additional cohort")]):
    for j,sd in enumerate(("0.5","1.0")):
        r=point[k]["levels"][sd]["spectral_advantage"]["noise_aware_spatial"]
        v=r["absolute_improvement_mps"]; lo,hi=r["paired_95pct_ci_mps"]
        axes[0].errorbar(v,3-i*2-j,xerr=[[v-lo],[hi-v]],marker=["o","s"][j],c=colors[i],capsize=3,ls="none")
axes[0].set(yticks=range(4),yticklabels=["256 fields · 1.0","256 fields · 0.5","64 fields · 1.0","64 fields · 0.5"],
            xlabel="Spatial minus spectral RMSE, m/s",xlim=(-.007,.079),ylim=(-.5,3.5))
axes[0].set_title("(a) Archived wind; noise SD in m/s",loc="left",fontsize=9,fontweight="bold")
for i,(name,r) in enumerate(summary["independent_synthetic"]["results"].items()):
    v=r["learned_separable_kriging"]["raw"]["rmse_mps"]-r["learned_spectral"]["raw"]["rmse_mps"]
    lo,hi=r["paired_kriging_minus_spectral_ci95_mps"]
    axes[1].errorbar(v,1-i,xerr=[[v-lo],[hi-v]],marker=["o","s"][i],c=colors[i],capsize=3,ls="none")
axes[1].set(yticks=[0,1],yticklabels=["Mismatch","Matched"],xlabel="Kriging minus spectral RMSE, m/s",
            xlim=(-.0057,.001),ylim=(-.5,1.5))
axes[1].set_title("(b) Independent synthetic control",loc="left",fontsize=9,fontweight="bold")
fig.savefig(args.output,metadata={"CreationDate":None})
