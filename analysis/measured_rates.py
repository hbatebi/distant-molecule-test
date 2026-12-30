"""Biphenyl ester: models and DFT against measured rate constants (kcal/mol, relative to X = H).
Second-order rate constants, methyl 4'-X-biphenyl-4-carboxylates, 85% methanol-water, 30 C:
Ananthakrishnanadar, P.; Kannan, N. J. Chem. Soc., Perkin Trans. 2 1984, 35-37, Table 2 (10^4 k / L mol-1 s-1)."""
import json
from math import log
from pathlib import Path
import numpy as np
ROOT = Path(__file__).resolve().parent.parent; K = dict(H=2.59, OMe=1.82, CN=5.90, NO2=6.81); X = ("OMe", "CN", "NO2")
E = np.array([-8.31446 * 303.15 / 4184 * log(K[s] / K["H"]) for s in X]); show = lambda n, v: print(f"{n:22s}" + "".join(f"{x:+7.2f}" for x in v) + f"   NO2-OMe {v[2] - v[0]:+.2f}   error {abs(v - E).mean():.2f}")
show("measured", E); far, span = [], []
files = sorted((ROOT / "results/families").glob("*.json"))
for i, f in enumerate(files):
    r = json.loads(f.read_text()); s = r["series"]["ester|biphenyl"]
    if i == 0: d = dict(zip(s["sub"], s["dft"])); show("DFT", np.array([d[x] - d["H"] for x in X]))
    m = dict(zip(s["sub"], s["model"])); v = np.array([m[x] - m["H"] for x in X]); show(r["model"], v); l = r["leak"]["ester|100"]; far.append(l["NO2"] - l["NMe2"]); span.append(v[2] - v[0])
print(len(files), "models, r(false effect, NO2-OMe) =", round(np.corrcoef(far, span)[0, 1], 2))
