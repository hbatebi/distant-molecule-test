"""D3(BJ) term of the full barriers of AIMNet2-rxn (parameters of wB97M-D3(BJ), two-body terms only, dftd3 1.7.0).
results/absolute.json holds the raw barriers without this term. Writes results/absolute_corrected.json."""
import json
from pathlib import Path
import numpy as np
from dftd3.interface import DispersionModel, RationalDampingParam
ROOT = Path(__file__).resolve().parent.parent
PAR = RationalDampingParam(s6=1.0, s8=0.3908, s9=0.0, a1=0.566, a2=3.128); H, B = 627.5094740631, 0.529177210903
d3 = lambda m: DispersionModel(np.array(m["z"]), np.array(m["x"]) / B).get_dispersion(PAR, grad=False)["energy"] * H
D = json.loads((ROOT / "experiments/absolute/data/absolute.json").read_text()); e = {k: float(d3(v)) for k, v in D["structures"].items()}
shift = {r: e[s[0]] - sum(e[x] for x in s[1:]) for r, s in D["reactions"].items()}
raw = json.loads((ROOT / "results/absolute.json").read_text()); out = {"d3_term": shift, "dft": raw["dft"], "models": {}}
for v, rows in raw["models"].items():
    out["models"][v] = [{k: (x + (shift[k] if "rxn" in m["checkpoint"] else 0) if k in shift else x) for k, x in m.items()} for m in rows]
    print(v, {k: f"{np.mean([abs(m[k] - raw['dft'][k]) for m in out['models'][v]]):.2f}" for k in shift})
(ROOT / "results/absolute_corrected.json").write_text(json.dumps(out, indent=0)); print({k: round(x, 3) for k, x in shift.items()})
S = json.loads((ROOT / "data/structures.json").read_text()); G = {}
for t in S: G.setdefault((t["reaction"], t["bridge"]), {})[t["sub"], t["side"]] = d3(t)
for rx in ("ester", "diels_alder"):
    c = [abs((g["NO2", 1] - g["NO2", 0]) - (g["NMe2", 1] - g["NMe2", 0])) for (r, _), g in G.items() if r == rx and ("NMe2", 0) in g]
    print(rx, f"largest change of NO2 minus NMe2: {max(c):.3f} kcal/mol")
