#!/usr/bin/env python3
"""Summary of repair round two. Standard library only. Energies in kcal/mol relative to X = H."""
import json
from pathlib import Path
R = next(p for p in (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parents[2] / "results" / "repair2") if p.exists()); LONG = ["biphenyl", "stilbene", "terphenyl"]
NEW = ["CH2", "bibenzyl", "ether", "amine", "amide", "azo", "quaterphenyl"]
FAM = {"RXN": "aimnet2-rxn", "NSE": "aimnet2-nse", "Standard": "aimnet2-wb97m-d3", "ALL": "aimnet2"}
mean = lambda v: sum(v) / len(v) if v else float("nan")
def mae(ev, k): return mean([abs(a - b) for a, b in zip(ev[k]["model"], ev[k]["dft"])])
def span(r): d = dict(zip(r["sub"], r["model"])); return d["NO2"] - d["NMe2"]
rel = {f.name.split("__")[0]: json.loads(f.read_text()) for f in R.glob("*__released.json")}
T = [json.loads(f.read_text()) for f in R.glob("*.json") if "released" not in f.name]
print(f"{len(T)} of 72 tasks finished\n\nBarrier of the hidden bridge: mean absolute error, wrong direction")
for fam, pre in FAM.items():
    C = [c for c in rel if c.startswith(pre)]
    a = "".join(f"{mean([mae(rel[c], f'barrier|{b}') for c in C]):8.2f} {sum(span(rel[c][f'barrier|{b}']) > .1 for c in C)}/{len(C)}" for b in LONG); s = ""
    for b in LONG:
        t = [r for q in T if q["arm"] == "bar_protected" and q["test"] == b and q["checkpoint"].startswith(pre) for r in q["runs"]]
        s += f"{mean([mae(r['eval'], f'barrier|{b}') for r in t]):8.2f} {sum(span(r['eval'][f'barrier|{b}']) > .1 for r in t)}/{len(t)}"
    print(f"  {fam:9s} released {a}\n  {'':9s} protected{s}")
print("\nAcidity error against DFT (NSE and Standard)")
ch = [c for c in rel if "rxn" not in c]; print(f"  {'':16s}" + "".join(f"{b:>11s}" for b in ["phenyl", "CH2CH2", "cinnamyl"] + LONG))
rows = {"released": [rel[c] for c in ch]}
for arm in ("bar_paired", "bar_protected", "bar_shuffled"): rows[arm] = [r["eval"] for q in T if q["arm"] == arm and "rxn" not in q["checkpoint"] for r in q["runs"]]
for k, v in rows.items(): print(f"  {k:16s}" + "".join(f"{mean([mae(e, f'acidity|{b}') for e in v]):11.2f}" for b in ["phenyl", "CH2CH2", "cinnamyl"] + LONG))
print("\nPredictions for new bridges, barrier NO2 minus NMe2 (no reference values in this package)")
print(f"  {'':26s}" + "".join(f"{b:>13s}" for b in NEW))
for fam, pre in FAM.items():
    e = [rel[c] for c in rel if c.startswith(pre)]; print(f"  {fam:9s}{'released':17s}" + "".join(f"{mean([span(x[f'barrier_new|{b}']) for x in e]):13.2f}" for b in NEW))
    for arm in ("bar_paired", "bar_protected", "bar_shuffled"):
        e = [r["eval"] for q in T if q["arm"] == arm and q["test"] == "none" and q["checkpoint"].startswith(pre) for r in q["runs"]]
        print(f"  {'':9s}{arm:17s}" + "".join(f"{mean([span(x[f'barrier_new|{b}']) for x in e]):13.2f}" for b in NEW))
