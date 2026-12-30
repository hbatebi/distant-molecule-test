#!/usr/bin/env python3
"""Summary of repair round four (local charge step). Standard library only. kcal/mol."""
import json
from pathlib import Path
R = next(p for p in (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parents[2] / "results" / "repair4") if p.exists()); LONG = ["biphenyl", "stilbene", "terphenyl"]
NEW = ["CH2", "bibenzyl", "ether", "amine", "amide", "azo", "quaterphenyl"]
FAM = {"RXN": "aimnet2-rxn", "NSE": "aimnet2-nse", "Standard": "aimnet2-wb97m-d3", "ALL": "aimnet2"}
mean = lambda v: sum(v) / len(v) if v else float("nan")
def mae(ev, k): return mean([abs(a - b) for a, b in zip(ev[k]["model"], ev[k]["dft"])])
def span(r, k="model"): d = dict(zip(r["sub"], r[k])); return d["NO2"] - d.get("NMe2", d.get("OMe"))   # the phenyl series has no NMe2
def lk(l, k): return max([abs(v) for w in l for v in l[w].get(k, {}).values()] or [0.0])
def cell(L, b): return f"{mean([mae(x, f'barrier|{b}') for x in L]):10.2f} {sum(span(x[f'barrier|{b}']) > .1 for x in L):3d}/{len(L):<3d}"
rel = {f.name.split("__")[0]: json.loads(f.read_text()) for f in R.glob("*__released.json")}
A = [json.loads(f.read_text()) for f in R.glob("*.json") if "released" not in f.name]
S = {q["checkpoint"]: q for q in A if q["arm"] == "scan"}; T = [q for q in A if q["arm"] != "scan"]
def runs(arm, test, pre): return [r for q in T if q["arm"] == arm and q["test"] == test and q["checkpoint"].startswith(pre) for r in q["runs"]]
print(f"{len(S)} of 12 scans and {len(T)} of 84 trainings finished; largest check deviation {max([q['check'] for q in S.values()] or [0]):.4f}")
print("\n1  Released weights, local charge step, no training. Error and wrong direction (NO2 minus NMe2 above +0.1)")
for fam, pre in FAM.items():
    s = [q for c, q in S.items() if c.startswith(pre)]
    if not s: continue
    print(f"  {fam}\n    {'length / A':12s}{'far molecule':>13s}{'phenyl':>18s}" + "".join(f"{b:>18s}" for b in LONG) + f"{'H barrier shift':>18s}")
    for l in s[0]["scan"]:
        v = [q["scan"][l] for q in s]; e = [x["eval"] for x in v]
        d = max(abs(q["scan"][l]["eval"][f"barrier|{b}"]["H_reaction"] - rel[q["checkpoint"]][f"barrier|{b}"]["H_reaction"]) for q in s for b in ["phenyl"] + LONG)
        print(f"    {'infinite' if float(l) > 1e6 else l:12s}{max(lk(x['leak'], 'barrier|phenyl') for x in v):13.3f}" + "".join(cell(e, b) for b in ["phenyl"] + LONG) + f"{d:18.2f}")
print("\n2  After training with the local step; the bridge named in the column was hidden\n" + " " * 30 + "".join(f"{b:>18s}" for b in LONG))
for fam, pre in FAM.items():
    print(f"  {fam}")
    rows = [("released", {b: [r for c, r in rel.items() if c.startswith(pre)] for b in LONG})] + [(a, {b: [r["eval"] for r in runs(a, b, pre)] for b in LONG}) for a in ("paired-4", "paired-2", "paired-8", "shuffled-4")]
    for lab, v in rows: print(f"    {lab:26s}" + "".join(cell(v[b], b) for b in LONG))
print("\n3  New bridges, NO2 minus NMe2 (reference values come from Fritz batch 7)\n" + " " * 36 + "".join(f"{b:>13s}" for b in NEW))
for fam, pre in FAM.items():
    for lab, e in (("released", [r for c, r in rel.items() if c.startswith(pre)]), ("local 4 A, no training", [q["scan"]["4.0"]["eval"] for c, q in S.items() if c.startswith(pre)]), ("paired-4", [r["eval"] for r in runs("paired-4", "none", pre)])):
        print(f"  {fam:10s}{lab:24s}" + "".join(f"{mean([span(x[f'barrier_new|{b}']) for x in e]):13.2f}" for b in NEW))
print("\n4  Side effects after training\n" + f"  {'':14s}{'far molecule, barrier':>23s}{'acidity':>10s}{'phenyl error':>14s}{'largest H shift':>17s}{'force rms':>11s}{'energy rms':>12s}")
H = [k + "|" + b for k in ("barrier", "hydration") for b in ["phenyl"] + LONG]
for a in ("paired-4", "paired-2", "paired-8", "shuffled-4"):
    q = [(x["checkpoint"], r) for x in T if x["arm"] == a for r in x["runs"]]
    if q: print(f"  {a:14s}{max(lk(r['leak'], 'barrier|phenyl') for _, r in q):23.3f}{max(lk(r['leak'], 'acidity|phenyl') for _, r in q):10.2f}{mean([mae(r['eval'], 'barrier|phenyl') for _, r in q]):14.2f}{max(abs(r['eval'][k]['H_reaction'] - rel[c][k]['H_reaction']) for c, r in q for k in H):17.2f}{mean([r['drift']['force_rms'] for _, r in q]):11.2f}{mean([r['drift']['energy_rms'] for _, r in q]):12.2f}")
