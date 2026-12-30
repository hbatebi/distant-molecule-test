#!/usr/bin/env python3
"""Distant-molecule test for your own reaction.

Needs two structures without a substituent: the reactant that will carry the substituent and the transition structure.
Further reactants are not needed, because their energies cancel.

    python check_reaction.py reactant.xyz ts.xyz --model aimnet2:aimnet2-rxn_1
    python check_reaction.py reactant.xyz ts.xyz --model mace:/path/to/file.model
    python check_reaction.py reactant.xyz ts.xyz --model my_model.py      (a file that defines `calculator`, any ASE calculator)

Second check, with a substituent bonded to the molecule (repeat for each substituent; --dft is optional):

    ... --substituent NO2 reactant_NO2.xyz ts_NO2.xyz --substituent NMe2 reactant_NMe2.xyz ts_NMe2.xyz --dft NO2=-0.61 NMe2=0.47

For neutral closed-shell molecules in the gas phase. All values in kcal/mol. In Python: check(calculator, reactant, ts).
"""
import argparse, json, runpy, sys
from pathlib import Path
import numpy as np
from ase.io import read
from distant_molecule_test import SUBSTITUENTS, _energy, _load, _rotations


def _molecule(f):
    a = read(f) if isinstance(f, (str, Path)) else f
    z = [int(n) for n in a.get_atomic_numbers()]
    if sum(z) % 2: raise ValueError(f"{f}: odd number of electrons. Only neutral closed-shell molecules are supported.")
    return z, np.asarray(a.get_positions(), float)


def _with_benzene(mol, far, distance):
    """Substituted benzene at `distance` from the outermost atom of the molecule, along x."""
    z, x = mol; f = np.asarray(far["x"], float); f = f - f.mean(0)
    return z + list(far["z"]), np.vstack([x, f + [x[:, 0].max() - f[:, 0].min() + distance, x[:, 1].mean(), x[:, 2].mean()]])


def check(calc, reactant, ts, distance=100.0, rotations=1):
    """Change of the barrier caused by a substituted benzene at `distance` (angstrom). Exact value: 0 for every entry.
    'false_effect' is the value with nitrobenzene minus the value with N,N-dimethylaniline."""
    far = _load()[1]; rot = _rotations(rotations); mols = [_molecule(reactant), _molecule(ts)]
    alone = [_energy(calc, *m, rot) for m in mols]; d = {}
    for s in SUBSTITUENTS:
        e = [_energy(calc, *_with_benzene(m, far[s], distance), rot) for m in mols]
        d[s] = (e[1] - e[0]) - (alone[1] - alone[0])
    return {"distance": distance, "change_of_barrier": d, "false_effect": d["NO2"] - d["NMe2"]}


def bonded(calc, reactant, ts, substituted, rotations=1):
    """Barrier with a bonded substituent minus barrier without. substituted: {label: (reactant, ts)}"""
    rot = _rotations(rotations); b = lambda r, t: _energy(calc, *_molecule(t), rot) - _energy(calc, *_molecule(r), rot)
    ref = b(reactant, ts); return {k: b(*v) - ref for k, v in substituted.items()}


def load_model(text):
    """aimnet2:<name>, mace:<file> or a Python file that defines `calculator`."""
    kind, _, name = text.partition(":")
    if kind == "aimnet2":
        from local_charge import load
        return load(name, length=None)          # released charge step
    if kind == "mace":
        from mace.calculators import MACECalculator
        import torch
        return MACECalculator(model_paths=name, device="cuda" if torch.cuda.is_available() else "cpu", default_dtype="float64")
    if not Path(text).is_file(): sys.exit(f"Model not understood: {text}. Use aimnet2:<name>, mace:<file> or a Python file.")
    v = runpy.run_path(text)
    if "calculator" not in v: sys.exit(f"{text} must define a variable named calculator.")
    return v["calculator"]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("reactant"); p.add_argument("ts"); p.add_argument("--model", required=True)
    p.add_argument("--distance", type=float, default=100.0, help="angstrom, default 100")
    p.add_argument("--rotations", type=int, default=1, help="24 for models that are not exactly rotation-invariant, for example Orb models")
    p.add_argument("--substituent", nargs=3, action="append", default=[], metavar=("LABEL", "REACTANT", "TS"))
    p.add_argument("--dft", nargs="*", default=[], metavar="LABEL=VALUE", help="reference effects relative to the unsubstituted compound")
    p.add_argument("--json", help="also write the result to this file"); a = p.parse_args(argv)
    if a.distance < 50: p.error("--distance must be at least 50 angstrom, otherwise real interactions are not negligible")
    dft = {k: float(v) for k, v in (x.split("=") for x in a.dft)}
    calc = load_model(a.model); r = check(calc, a.reactant, a.ts, a.distance, a.rotations); f = r["false_effect"]
    print(f"1  Change of the barrier by a benzene {a.distance:g} A away (exact value 0)")
    for s, v in r["change_of_barrier"].items(): print(f"   C6H5-{s:5s}{v:+8.2f}")
    print(f"   False effect, NO2 minus NMe2: {f:+.2f} kcal/mol")
    worst = max(abs(f), *map(abs, r["change_of_barrier"].values()))
    if worst < 0.05: print("   No false effect found. This alone does not show that the model is accurate; see the second check.")
    else: print(f"   The model responds to a molecule that cannot matter, by up to {worst:.2f} kcal/mol. Do not interpret substituent\n   trends of this size without reference calculations.")
    if a.substituent:
        b = r["bonded"] = bonded(calc, a.reactant, a.ts, {k: (x, y) for k, x, y in a.substituent}, a.rotations)
        print("2  Effect of the bonded substituent on the barrier, relative to the unsubstituted compound")
        for k, v in b.items(): print(f"   {k:8s}{v:+8.2f}" + (f"   DFT {dft[k]:+.2f}   error {v - dft[k]:+.2f}" + ("   WRONG DIRECTION" if v * dft[k] < 0 else "") if k in dft else ""))
        print("   Compare size and direction with chemical expectation or with DFT for a few representative compounds.")
        r["dft"] = dft
    if a.json: Path(a.json).write_text(json.dumps(r, indent=1))
    return r


if __name__ == "__main__": main()
