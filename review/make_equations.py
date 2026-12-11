"""Typeset the displayed LaTeX expressions as vector PDF for the offline proof."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import mathtext
from matplotlib.font_manager import FontProperties
root = Path(__file__).resolve().parent
out = Path(sys.argv[1])
out.mkdir(parents=True, exist_ok=True)
matplotlib.rcParams.update({"mathtext.fontset":"stix","pdf.fonttype":42})
for doc in ["Manuscript","Supplement"]:
    equations = [s[4:-1] for s in (root/f"{doc}.tex").read_text().splitlines() if s.startswith(r"\Eq{")]
    for i,expr in enumerate(equations,1):
        mathtext.math_to_image("$"+expr+"$",out/f"{doc}-{i}.pdf",prop=FontProperties(size=12),format="pdf")
