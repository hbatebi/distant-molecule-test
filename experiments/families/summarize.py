#!/usr/bin/env python3
"""Does the effect of a molecule 100 A away predict which model gets substituent effects wrong? kcal/mol."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; mean = lambda v: sum(v) / len(v) if v else float("nan")
FAM = lambda m: "AIMNet2-" + m.split("-", 1)[1].rsplit("_", 1)[0] if m.startswith("aimnet2") else ("MACE-POLAR" if "POLAR" in m else m.split("-")[0] + ("-" + m.split("-", 1)[1] if m.startswith(("MACE", "Orb")) and "-" in m else ""))
REMOTE = {"ester": ["biphenyl", "stilbene", "terphenyl", "CH2", "bibenzyl", "ether", "amine", "amide", "azo", "quaterphenyl"], "diels_alder": ["biphenyl", "stilbene", "terphenyl", "ether", "amine", "amide", "azo"], "hydration": ["biphenyl", "stilbene", "terphenyl"]}
def span(q, k): d = dict(zip(q["sub"], q[k])); return d["NO2"] - d["NMe2"]
def corr(a, b):
    ma, mb = mean(a), mean(b); sa = sum((x - ma) ** 2 for x in a) ** .5; sb = sum((x - mb) ** 2 for x in b) ** .5
    return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (sa * sb) if sa * sb else float("nan")
def rank(v): return [sum(w < x for w in v) + (sum(w == x for w in v) - 1) / 2 for x in v]
DIRS = (H / "results", H / "known") if (H / "results").exists() else (H.parents[1] / "results" / "families",)
M = [json.loads(f.read_text()) for d in DIRS for f in sorted(d.glob("*.json"))]
assert len({r["model"] for r in M}) == len(M), "a model occurs twice"
rows = {}
for r in M:
    for rx, B in REMOTE.items():
        e = [span(r["series"][f"{rx}|{b}"], "model") - span(r["series"][f"{rx}|{b}"], "dft") for b in B]; l = r["leak"][f"{rx}|100"]
        w = sum(span(r["series"][f"{rx}|{b}"], "model") * span(r["series"][f"{rx}|{b}"], "dft") < 0 for b in B)
        n = mean([abs(span(r["series"][f"{rx}|{b}"], "model") - span(r["series_repeat"][f"{rx}|{b}"], "model")) for b in B]) if "series_repeat" in r else float("nan")
        rows[r["model"], rx] = (l["NO2"] - l["NMe2"], mean(e), mean([abs(x) for x in e]), w, len(B), n)
for rx in REMOTE:
    print(f"\n{rx}: NO2 minus NMe2, {len(REMOTE[rx])} remote bridges\n  {'model':22s}{'far molecule':>13s}{'mean signed error':>19s}{'mean abs. error':>17s}{'wrong sign':>12s}{'noise':>8s}")
    for r in M: v = rows[r["model"], rx]; print(f"  {r['model']:22s}{v[0]:13.2f}{v[1]:19.2f}{v[2]:17.2f}{v[3]:9d}/{v[4]:<2d}{v[5]:8.2f}")
print("\nCorrelation of the far-molecule effect with the mean signed error (r, rank r), and of its size with the mean absolute error")
fam = sorted({FAM(r["model"]) for r in M})
for rx in REMOTE:
    a = [rows[r["model"], rx] for r in M]; g = [[rows[r["model"], rx] for r in M if FAM(r["model"]) == f] for f in fam]; g = [(mean([x[0] for x in q]), mean([x[1] for x in q]), mean([x[2] for x in q]), mean([abs(x[0]) for x in q])) for q in g]
    p, q = [x[0] for x in a], [x[1] for x in a]; s, t = [abs(x[0]) for x in a], [x[2] for x in a]
    print(f"  {rx:12s} {len(a):2d} models   signed {corr(p, q):5.2f} {corr(rank(p), rank(q)):5.2f}   size {corr(s, t):5.2f} {corr(rank(s), rank(t)):5.2f}   |  {len(g):2d} families  signed {corr([x[0] for x in g], [x[1] for x in g]):5.2f}   size {corr([x[3] for x in g], [x[2] for x in g]):5.2f}")
print("  families:", ", ".join(fam))
