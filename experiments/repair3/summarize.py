#!/usr/bin/env python3
"""Summary of repair round three. Standard library only. kcal/mol."""
import json
from pathlib import Path
R = next(p for p in (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parents[2] / "results" / "repair3") if p.exists()); LONG = ["biphenyl", "stilbene", "terphenyl"]
NEW = ["CH2", "bibenzyl", "ether", "amine", "amide", "azo", "quaterphenyl"]
FAM = {"RXN": "aimnet2-rxn", "NSE": "aimnet2-nse", "Standard": "aimnet2-wb97m-d3", "ALL": "aimnet2"}
mean = lambda v: sum(v) / len(v) if v else float("nan")
def mae(ev, k): return mean([abs(a - b) for a, b in zip(ev[k]["model"], ev[k]["dft"])])
def span(r, k="model"): d = dict(zip(r["sub"], r[k])); return d["NO2"] - d["NMe2"]
rel = {f.name.split("__")[0]: json.loads(f.read_text()) for f in R.glob("*__released.json")}
T = [json.loads(f.read_text()) for f in R.glob("*.json") if "released" not in f.name]
def runs(arm, test, pre): return [r for q in T if q["arm"] == arm and q["test"] == test and q["checkpoint"].startswith(pre) for r in q["runs"]]
print(f"{len(T)} of 72 tasks finished\n\n1  Influence of a molecule 100 A away (true value 0), mean absolute")
def lk(l, w, k): return mean([abs(v) for v in l[w].get(k, {}).values()])
print(f"  {'':34s}{'ester barrier':>15s}{'biphenyl ester':>16s}{'hydration':>11s}{'acidity':>9s}")
for w, name in (("train", "training spectators"), ("test", "unseen small molecules"), ("aryl", "unseen substituted biphenyl and stilbene")):
    print(f"  {name}")
    for lab, L in [("released", [r["leak"] for r in rel.values()])] + [(a, [r["leak"] for q in T if q["arm"] == a for r in q["runs"]]) for a in ("phys_only", "phys_paired", "phys_shuffled")]:
        c = [mean([x for x in (lk(l, w, k) for l in L if k in l[w])]) for k in ("barrier|phenyl", "barrier|biphenyl", "hydration|phenyl", "acidity|phenyl")]
        print(f"    {lab:32s}{c[0]:15.2f}{c[1]:16.2f}{c[2]:11.2f}{c[3]:9.2f}")
print("\n2  Ester barrier, remote substituent: mean absolute error, wrong direction (NO2 minus NMe2 above +0.1)")
print(f"  {'':28s}" + "".join(f"{b:>18s}" for b in LONG))
for fam, pre in FAM.items():
    print(f"  {fam}")
    e = [r for c, r in rel.items() if c.startswith(pre)]; rows = [("released", {b: e for b in LONG}), ("phys_only (no DFT)", {b: [r["eval"] for r in runs("phys_only", "none", pre)] for b in LONG}),
        ("phys_paired, bridge hidden", {b: [r["eval"] for r in runs("phys_paired", b, pre)] for b in LONG}), ("phys_shuffled", {"biphenyl": [r["eval"] for r in runs("phys_shuffled", "biphenyl", pre)], "stilbene": [], "terphenyl": []})]
    for lab, v in rows: print(f"    {lab:26s}" + "".join(f"{mean([mae(x, f'barrier|{b}') for x in v[b]]):10.2f} {sum(span(x[f'barrier|{b}']) > .1 for x in v[b]):3d}/{len(v[b]):<3d}" for b in LONG))
print("\n3  Predictions for new bridges, NO2 minus NMe2 (no reference values in this package)\n" + " " * 36 + "".join(f"{b:>13s}" for b in NEW))
for fam, pre in FAM.items():
    for lab, e in (("released", [r for c, r in rel.items() if c.startswith(pre)]), ("phys_only", [r["eval"] for r in runs("phys_only", "none", pre)]), ("phys_paired", [r["eval"] for r in runs("phys_paired", "none", pre)])):
        print(f"  {fam:10s}{lab:24s}" + "".join(f"{mean([span(x[f'barrier_new|{b}']) for x in e]):13.2f}" for b in NEW))
print("\n4  Acidity error against DFT (NSE, Standard)")
B = ["phenyl", "CH2CH2", "cinnamyl"] + LONG; print(f"  {'':16s}" + "".join(f"{b:>11s}" for b in B))
for lab, e in (("released", [r for c, r in rel.items() if "rxn" not in c]), ("phys_only", [r["eval"] for q in T if q["arm"] == "phys_only" and "rxn" not in q["checkpoint"] for r in q["runs"]]), ("phys_paired", [r["eval"] for q in T if q["arm"] == "phys_paired" and "rxn" not in q["checkpoint"] for r in q["runs"]])):
    print(f"  {lab:16s}" + "".join(f"{mean([mae(x, f'acidity|{b}') for x in e]):11.2f}" for b in B))

print("\n5  Side effects")
H = [k + "|" + b for k in ("barrier", "hydration") for b in ["phenyl"] + LONG]
print(f"  {'':18s}{'phenyl ester error':>20s}{'largest change of an X = H reaction':>38s}{'force rms':>12s}{'energy rms':>12s}")
print(f"  {'released':18s}{mean([mae(r, 'barrier|phenyl') for r in rel.values()]):20.2f}")
for a in ("phys_only", "phys_paired", "phys_shuffled"):
    q = [(x["checkpoint"], r) for x in T if x["arm"] == a for r in x["runs"]]
    if q: print(f"  {a:18s}{mean([mae(r['eval'], 'barrier|phenyl') for _, r in q]):20.2f}{max(abs(r['eval'][k]['H_reaction'] - rel[c][k]['H_reaction']) for c, r in q for k in H):38.2f}{mean([r['drift']['force_rms'] for _, r in q]):12.2f}{mean([r['drift']['energy_rms'] for _, r in q]):12.2f}")
