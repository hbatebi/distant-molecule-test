#!/usr/bin/env python3
"""Summary: NO2 minus NMe2 (kcal/mol), mean over models, and number of models with a positive value."""
import json, re
from pathlib import Path
R = next(p for p in (Path(__file__).resolve().parent / "results", Path(__file__).resolve().parents[2] / "results" / "transfer") if p.exists()); mean = lambda v: sum(v) / len(v) if v else float("nan")
def span(r): d = dict(zip(r["sub"], r["model"])); return d["NO2"] - d["NMe2"]
X = {}
for f in sorted(R.glob("*.json")): X.setdefault(re.sub(r"_seed\d$", "", f.stem.split("__")[1] if f.stem.count("__") == 1 else f.stem.split("__", 1)[1]), []).append(json.loads(f.read_text()))
K = [k for k in next(iter(X.values()))[0] if k != "leak"] if X else []
print("The ester barrier should fall (negative), the Diels-Alder barrier should rise (positive).\n")
order = [k for k in ("released", "local-2", "local-4", "local-8", "repair2_bar_protected", "repair3_phys_only", "repair3_phys_paired", "repair4_paired-4") if k in X]
print(f"{'':24s}" + "".join(f"{k:>24s}" for k in order))
for k in K: print(f"{k:24s}" + "".join(f"{mean([span(r[k]) for r in X[o]]):15.2f} {sum(span(r[k]) > 0 for r in X[o]):3d}/{len(X[o]):<4d}" for o in order))
for w in ("ester", "da"): print(f"{'far molecule, ' + w:24s}" + "".join(f"{mean([r['leak'][w]['NO2'] - r['leak'][w]['NMe2'] for r in X[o]]):15.2f}{'':9s}" for o in order))
