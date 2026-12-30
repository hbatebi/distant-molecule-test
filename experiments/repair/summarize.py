#!/usr/bin/env python3
"""Summary of the repair test. Standard library only. All errors in kcal/mol, relative to X = H."""
import json
from pathlib import Path
R = Path(__file__).resolve().parent / "results"
LONG = ["biphenyl", "stilbene", "terphenyl"]; ARMS = ["hyd_plain", "hyd_paired", "bar_plain", "bar_paired", "bar_shuffled"]
FAM = {"RXN": "aimnet2-rxn", "NSE": "aimnet2-nse", "Standard": "aimnet2-wb97m-d3"}
mean = lambda v: sum(v) / len(v) if v else float("nan")
def mae(ev, k): return mean([abs(a - b) for a, b in zip(ev[k]["model"], ev[k]["dft"])])
def span(r, key="model"): d = dict(zip(r["sub"], r[key])); return d["NO2"] - d["NMe2"]
rel = {f.name.split("__")[0]: json.loads(f.read_text()) for f in R.glob("*__released.json")}
T = [json.loads(f.read_text()) for f in R.glob("*.json") if "released" not in f.name]
print(f"{len(T)} of 180 tasks finished\n")
print("Barrier of the held-out bridge: mean absolute error, and wrong direction (NO2 minus NMe2 above +0.1)")
print(f"{'':24s}{'biphenyl':>18s}{'stilbene':>18s}{'terphenyl':>18s}{'all':>10s}")
z = [mean([abs(x) for x in next(iter(rel.values()))[f"barrier|{b}"]["dft"]]) for b in LONG] if rel else [0, 0, 0]
print(f"  {'no effect predicted':22s}" + "".join(f"{a:10.2f} {'':>7s}" for a in z) + f"{mean(z):10.2f}   (trivial baseline)")
for fam, pre in list(FAM.items()) + [("ALL", "aimnet2")]:
    print(fam); C = [c for c in rel if c.startswith(pre)]
    row = lambda name, cells, tot: print(f"  {name:22s}" + "".join(f"{a:10.2f} {b:>7s}" for a, b in cells) + f"{tot:10.2f}")
    cells = [(mean([mae(rel[c], f"barrier|{b}") for c in C]), f"{sum(span(rel[c][f'barrier|{b}']) > .1 for c in C)}/{len(C)}") for b in LONG]
    row("released", cells, mean([a for a, _ in cells]))
    for arm in ARMS:
        cells = []
        for b in LONG:
            t = [r for t in T if t["arm"] == arm and t["test"] == b and t["checkpoint"].startswith(pre) for r in t["runs"]]
            cells.append((mean([mae(r["eval"], f"barrier|{b}") for r in t]), f"{sum(span(r['eval'][f'barrier|{b}']) > .1 for r in t)}/{len(t)}"))
        row(arm, cells, mean([a for a, _ in cells]))
print("\nSide effects, all checkpoints: errors against DFT, and drift from the released model")
print(f"  {'':22s}{'hydration, held out':>20s}{'phenyl ester':>14s}{'acidity':>10s}{'drift E':>10s}{'drift F':>10s}")
ac = lambda ev: [mae(ev, k) for k in ev if k.startswith("acidity")]
print(f"  {'released':22s}{mean([mae(rel[c], f'hydration|{b}') for c in rel for b in LONG]):20.2f}{mean([mae(rel[c], 'barrier|phenyl') for c in rel]):14.2f}{mean([v for c in rel for v in ac(rel[c])]):10.2f}")
for arm in ARMS:
    t = [(q["test"], r) for q in T if q["arm"] == arm for r in q["runs"]]
    print(f"  {arm:22s}{mean([mae(r['eval'], f'hydration|{b}') for b, r in t]):20.2f}{mean([mae(r['eval'], 'barrier|phenyl') for _, r in t]):14.2f}{mean([v for _, r in t for v in ac(r['eval'])]):10.2f}{mean([r['drift']['energy_rms'] for _, r in t]):10.2f}{mean([r['drift']['force_rms'] for _, r in t]):10.2f}")
