#!/usr/bin/env python3
"""Summary of the path analysis. Standard library only. NO2 minus NMe2 barrier differences in kcal/mol."""
import json
from math import sqrt
from pathlib import Path
H = Path(__file__).resolve().parent; R = {}; RES = next(p for p in (H / "results", H.parents[1] / "results" / "pathway") if p.exists())
for f in sorted(RES.glob("*.json")): c, t = f.stem.split("__"); R.setdefault(t, {})[c] = json.loads(f.read_text())
DFT = json.loads((H / "data" / "dft.json").read_text()); span = lambda d: d["NO2"] - d["NMe2"]
ES = [f"barrier|{b}" for b in ("biphenyl", "stilbene", "terphenyl")] + [f"barrier_new|{b}" for b in ("CH2", "bibenzyl", "ether", "amine", "amide", "azo", "quaterphenyl")]
DA = [f"da_endo|{b}" for b in ("biphenyl", "stilbene", "terphenyl", "ether", "amine", "amide", "azo")]
dft = lambda k: span(DFT[k.replace("barrier_new", "barrier")])
mean = lambda v: sum(v) / len(v) if v else float("nan")
def corr(a, b):
    x, y = mean(a), mean(b); s = sqrt(sum((i - x) ** 2 for i in a) * sum((j - y) ** 2 for j in b)); return sum((i - x) * (j - y) for i, j in zip(a, b)) / s if s else float("nan")
def parts(r, keys, ch="main"): return [(span(r[k]["total"]), span(r[k]["through"][ch]), dft(k)) for k in keys]
rel = R.get("released", {}); CK = sorted(rel); print(f"{len(CK)} of 12 released models\n")
if not CK: raise SystemExit("No results.")
for name, keys, rx in (("ESTER, 10 bridges", ES, "ester"), ("DIELS-ALDER, 7 bridges", DA, "da")):
    print(f"{name}   mean DFT effect {mean([dft(k) for k in keys]):+.2f}\n  {'model':22s}{'false effect':>13s}{'held m':>8s}{'total':>8s}{'through':>9s}{'shared':>8s}{'shared, range over choices':>28s}{'error total':>13s}{'error through':>15s}{'wrong (total, through)':>24s}")
    F, S, ET, EP, AT, AP, WT, WP = ([] for _ in range(8)); wide = []
    for c in CK:
        p = parts(rel[c], keys); fe = span(rel[c]["distant"][rx]["total"]); f0 = span(rel[c]["distant"][rx]["through"])
        t, q = mean([a for a, _, _ in p]), mean([b for _, b, _ in p]); alt = [t - mean([b for _, b, _ in parts(rel[c], keys, ch)]) for ch in rel[c][keys[0]]["through"] if ch not in ("main", "substituent only")]
        et, ep = mean([a - d for a, _, d in p]), mean([b - d for _, b, d in p]); wt, wp = sum(a * d < 0 for a, _, d in p), sum(b * d < 0 for _, b, d in p)
        F.append(fe); S.append(t - q); ET.append(et); EP.append(ep); WT.append(wt); WP.append(wp); AT += [abs(a - d) for a, _, d in p]; AP += [abs(b - d) for _, b, d in p]; wide.append(max(alt) - min(alt))
        print(f"  {c:22s}{fe:+13.2f}{f0:+8.2f}{t:+8.2f}{q:+9.2f}{t - q:+8.2f}{min(alt):+17.2f} to {max(alt):+.2f}{'':3s}{et:+10.2f}{ep:+15.2f}{wt:12d}, {wp}")
    n = len(keys)
    print(f"  mean absolute error: total {mean(AT):.2f}, through {mean(AP):.2f}     wrong direction: total {sum(WT)}/{n * len(CK)}, through {sum(WP)}/{n * len(CK)}")
    if len(CK) > 2:
        a, b, d = corr(S, F), corr(ET, F), corr(EP, F)
        print(f"  A  shared part against false effect                     r = {a:+.2f}   (support: at least +0.70)")
        print(f"  B  error against false effect, unmodified model          r = {b:+.2f}")
        print(f"     error against false effect, m held constant           r = {d:+.2f}   (support: at most half of the line above)")
        print(f"  C  shared part against signed error                      r = {corr(S, ET):+.2f}")
        print(f"  D  range over the choice of m, mean {mean(wide):.2f}; mean size of the shared part {mean([abs(x) for x in S]):.2f}   (usable: range below half)")
        ok = a >= .7 and abs(d) <= .5 * abs(b) and mean(wide) < .5 * mean([abs(x) for x in S]); print(f"  Criteria A, B and D fulfilled: {'YES' if ok else 'NO'}")
    print()
print("FURTHER TRAINING   change of the mean effect against the released model, split into the two parts, and errors")
print(f"  {'':16s}{'':14s}{'models':>7s}{'total':>8s}{'through':>9s}{'shared':>8s}{'d total':>9s}{'d through':>11s}{'d shared':>10s}{'MAE total':>11s}{'MAE through':>13s}")
for rx, keys in (("ester, 7 new", ES[3:]), ("Diels-Alder, 7", DA)):
    b0 = {c: (mean([a for a, _, _ in parts(rel[c], keys)]), mean([b for _, b, _ in parts(rel[c], keys)])) for c in CK}
    for lab, tag in (("released", "released"), ("DFT data", "bar_protected"), ("distance only", "phys_only"), ("DFT + distance", "phys_paired")):
        X = [(c, parts(r, keys)) for t, v in R.items() if t.split("_seed")[0] == tag for c, r in v.items() if c in b0]
        if not X: continue
        t = mean([mean([a for a, _, _ in p]) for _, p in X]); q = mean([mean([b for _, b, _ in p]) for _, p in X]); dt = mean([mean([a for a, _, _ in p]) - b0[c][0] for c, p in X]); dq = mean([mean([b for _, b, _ in p]) - b0[c][1] for c, p in X])
        print(f"  {rx:16s}{lab:14s}{len(X):7d}{t:+8.2f}{q:+9.2f}{t - q:+8.2f}{dt:+9.2f}{dq:+11.2f}{dt - dq:+10.2f}{mean([abs(a - d) for _, p in X for a, _, d in p]):11.2f}{mean([abs(b - d) for _, p in X for _, b, d in p]):13.2f}")
