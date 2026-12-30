#!/usr/bin/env python3
"""Summary of the probe. Standard library only. kcal/mol."""
import json
from pathlib import Path
R = {f.stem: json.loads(f.read_text()) for f in sorted((next(p for p in (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parents[2] / "results" / "probe") if p.exists())).glob("*.json"))}
rel = {k.split("__")[0]: v for k, v in R.items() if k.endswith("released")}
print("1  Barrier of the ester when a substituted benzene is far away: X = NO2 minus X = NMe2. The true value is 0.")
print(f"{'':22s}" + "".join(f"{d + ' A':>10s}" for d in ("10.0", "20.0", "50.0", "100.0", "200.0")) + "   charge on reactant, NMe2 / NO2 at 100 A")
for c, r in rel.items():
    s = r["spectator"]["barrier"]; f = lambda d: s[d]["reaction"]["NO2"] - s[d]["reaction"]["NMe2"]; q = s["100.0"]["charge_on_reactant"]
    print(f"{c:22s}" + "".join(f"{f(d):10.2f}" for d in ("10.0", "20.0", "50.0", "100.0", "200.0")) + f"   {q['NMe2'][0]:8.3f} {q['NO2'][0]:8.3f}")
for name in ("hydration", "acidity"):
    v = [(c, r["spectator"][name]["100.0"]["reaction"]) for c, r in rel.items() if name in r["spectator"]]
    print(f"   {name} at 100 A: " + "  ".join(f"{c[8:]} {x['NO2'] - x['NMe2']:.2f}" for c, x in v))
sp = lambda d: d["NO2"] - d["NMe2"]
print("\n2  Remote substituents, NO2 minus NMe2: normal model, and with the global charge correction frozen")
for b in ("barrier|biphenyl", "barrier|stilbene", "barrier|terphenyl", "hydration|biphenyl", "hydration|terphenyl"):
    d = next(iter(rel.values()))["series"][b]["dft"]; print(f"   {b}   DFT {sp(d):.2f}")
    print("      normal " + " ".join(f"{sp(r['series'][b]['full']):6.2f}" for r in rel.values()))
    print("      frozen " + " ".join(f"{sp(r['series'][b]['global_frozen']):6.2f}" for r in rel.values()))
print("   order: " + " ".join(c[8:] for c in rel))
n = len(R) - len(rel); print(f"\n{len(rel)} released and {n} repaired models analysed")
