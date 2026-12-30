#!/usr/bin/env python3
"""Distant-molecule test for any machine-learned interatomic potential with an ASE calculator.

A substituted benzene is placed far away from a reaction. It cannot influence the barrier, so
the change it causes must be zero. The printed value is

    [barrier with C6H5NO2 at distance d]  -  [barrier with C6H5NMe2 at distance d]     in kcal/mol

Use it in Python:

    from distant_molecule_test import false_effect
    false_effect(calculator)                          # {'ester': ..., 'diels_alder': ...}

A value of zero does not show that a model is accurate. It can still transmit too little through
a molecule, which substituent_effects(calculator) compares with DFT.
"""
import json
from pathlib import Path
import numpy as np
from ase import Atoms

DATA = Path(__file__).resolve().parent / "data"
EV_TO_KCAL = 23.060548
SUBSTITUENTS = ("NMe2", "OMe", "H", "CN", "NO2")


def _load():
    groups = {}
    for d in json.loads((DATA / "structures.json").read_text()):
        groups.setdefault((d["reaction"], d["bridge"]), {})[d["sub"], d["side"]] = d
    return groups, json.loads((DATA / "spectators.json").read_text())


def _energy(calc, z, x, rotations):
    x = np.asarray(x, float); x = x - x.mean(0); e = []
    for q in rotations:
        a = Atoms(z, x @ q); a.info.update(charge=0, spin=1, charge_spin=[0, 1], external_field=[0.0, 0.0, 0.0])
        a.calc = calc
        e.append(float(np.asarray(a.get_potential_energy()).reshape(-1)[0]))
    return float(np.mean(e)) * EV_TO_KCAL


def _rotations(n, seed=1):
    if n <= 1: return [np.eye(3)]
    r = np.random.default_rng(seed); q = [np.linalg.qr(r.normal(size=(3, 3)))[0] for _ in range(n)]
    return [m * np.sign(np.linalg.det(m)) for m in q]


def false_effect(calc, distance=100.0, reactions=("ester", "diels_alder"), rotations=1):
    """Change of the barrier (kcal/mol) caused by a molecule at `distance` (angstrom). Exact value: 0.
    Use rotations=24 for models that are not exactly invariant to rotation, for example Orb models."""
    groups, far = _load(); rot = _rotations(rotations); out = {}
    for rx in reactions:
        g = groups[rx, "phenyl"]; barrier = {}
        for s in ("NMe2", "NO2"):
            f = np.asarray(far[s]["x"]); f = f - f.mean(0); e = []
            for side in (0, 1):
                m = g["H", side]; x = np.asarray(m["x"])
                shift = [x[:, 0].max() - f[:, 0].min() + distance, x[:, 1].mean(), x[:, 2].mean()]
                e.append(_energy(calc, list(m["z"]) + list(far[s]["z"]), np.vstack([x, f + shift]), rot))
            barrier[s] = e[1] - e[0]
        out[rx] = barrier["NO2"] - barrier["NMe2"]
    return out


def substituent_effects(calc, reactions=("ester", "diels_alder"), rotations=1):
    """NO2 minus NMe2 barrier difference (kcal/mol) for the remote bridges: {reaction: {bridge: (model, DFT)}}.
    Compounds without a bridge ("phenyl") are left out. They were not part of the comparison, and the
    ester series without a bridge in structures.json contains no NMe2 compound."""
    groups, _ = _load(); rot = _rotations(rotations); out = {}
    for (rx, bridge), g in groups.items():
        if rx not in reactions or bridge == "phenyl": continue
        m = {s: _energy(calc, g[s, 1]["z"], g[s, 1]["x"], rot) - _energy(calc, g[s, 0]["z"], g[s, 0]["x"], rot) for s in ("NMe2", "NO2")}
        r = {s: g[s, 1]["E"] - g[s, 0]["E"] for s in ("NMe2", "NO2")}
        out.setdefault(rx, {})[bridge] = (m["NO2"] - m["NMe2"], r["NO2"] - r["NMe2"])
    return out


def report(calc, distance=100.0, reactions=("ester", "diels_alder"), rotations=1):
    """Print the false effect (4 energies per reaction and rotation) and the comparison with DFT (4 per bridge)."""
    for rx, v in false_effect(calc, distance, reactions, rotations).items():
        print(f"{rx:12s} false effect at {distance:g} A: {v:+.2f} kcal/mol   (expected: 0)")
    for rx, b in substituent_effects(calc, reactions, rotations).items():
        e = [m - d for m, d in b.values()]
        print(f"{rx:12s} mean error, remote substituents: {np.mean(e):+.2f} kcal/mol   wrong direction: {sum(m * d < 0 for m, d in b.values())}/{len(e)}")
