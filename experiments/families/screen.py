#!/usr/bin/env python3
"""Distant-molecule test and substituent effects for one pretrained model.   python screen.py MODEL

A  leak      A substituted benzene stands 100 A away from the X = H reaction. True effect: zero.
B  series    Barrier of each substituent relative to H, compared with DFT (wB97M-D3BJ/def2-TZVPP).
C  noise     Everything is done twice with different orientations. True difference: zero.
             Orb models are not exactly rotation-invariant, so each value is a mean over 24 orientations.
No training. Neutral closed-shell molecules only."""
import json, sys, time
from pathlib import Path
import numpy as np
from ase import Atoms
HERE = Path(__file__).resolve().parent; W = HERE / "weights"; K = 23.060548; SUB = ["NMe2", "OMe", "H", "CN", "NO2"]; NROT = 24


def orb(fn):
    from orb_models.forcefield import pretrained
    from orb_models.forcefield.inference.calculator import ORBCalculator
    m, ad = getattr(pretrained, fn)(weights_path=str(W / "orb" / f"{fn}.ckpt"), device=DEV, precision="float64", compile=False)
    return ORBCalculator(m, atoms_adapter=ad, device=DEV)


def aceff(repo):
    from torchmdnet.calculators import TMDNETCalculator
    f = sorted((W / repo).glob("*.ckpt")); assert f, f"no checkpoint in {W / repo}"
    return TMDNETCalculator(str(f[-1]), device=DEV, max_num_neighbors=128)


def mace(kind):
    from mace.calculators import MACECalculator
    f = sorted((W / kind).glob("*.model")); assert f, f"no checkpoint in {W / kind}"
    return MACECalculator(model_paths=str(f[-1]), device=DEV, default_dtype="float64", **({"model_type": "PolarMACE"} if "POLAR" in kind else {}))


def uma(name):
    import torch
    from fairchem.core import FAIRChemCalculator, pretrained_mlip
    from fairchem.core.units.mlip_unit.api.inference import InferenceSettings
    p = pretrained_mlip.get_predict_unit(name, device=DEV, inference_settings=InferenceSettings(base_precision_dtype=torch.float64, execution_mode="general", merge_mole=False))
    return FAIRChemCalculator(p, task_name="omol")


def dpa(size):
    from deepmd.calculator import DP
    f = sorted(p for p in (W / "DPA4-OMol").rglob("*.pt") if size.lower() in p.name.lower()); assert f, f"no {size} checkpoint"
    print("checkpoint", f[-1].name, flush=True); return DP(model=str(f[-1]))


MODELS = {"OrbMol": lambda: orb("orb_v3_conservative_omol"), "OrbMol-v2": lambda: orb("orbmol_v2"),
          "AceFF-1.0": lambda: aceff("AceFF-1.0"), "AceFF-1.1": lambda: aceff("AceFF-1.1"), "AceFF-2.0": lambda: aceff("AceFF-2.0"),
          **{k: (lambda k=k: mace(k)) for k in ("MACE-OFF23", "MACE-OMOL", "MACE-POLAR-S", "MACE-POLAR-M", "MACE-POLAR-L")},
          "DPA4-Air": lambda: dpa("Air"), "DPA4-Plus": lambda: dpa("Plus"),
          "UMA-s-1.2.1": lambda: uma("uma-s-1p2p1"), "UMA-m-1.1": lambda: uma("uma-m-1p1"), "eSEN-sm": lambda: uma("esen-sm-conserving-all-omol")}


def rotations(n, seed):
    r = np.random.default_rng(seed); Q = [np.linalg.qr(r.normal(size=(3, 3)))[0] for _ in range(n)]; return [q * np.sign(np.linalg.det(q)) for q in Q]


def energy(calc, z, x, rot):
    x = np.asarray(x); x = x - x.mean(0); return float(np.mean([single(calc, z, x @ q) for q in rot]))


def single(calc, z, x):
    a = Atoms(z, x); a.info.update(charge=0, spin=1, charge_spin=[0, 1], external_field=[0.0, 0.0, 0.0]); a.calc = calc; calc.reset() if hasattr(calc, "reset") else None
    return float(np.asarray(a.get_potential_energy()).reshape(-1)[0]) * K


def main(name, calc):
    T = json.loads((HERE / "data" / "structures.json").read_text()); S = json.loads((HERE / "data" / "spectators.json").read_text()); t0 = time.time()
    G = {}
    for d in T: G.setdefault((d["reaction"], d["bridge"]), {})[d["sub"], d["side"]] = d
    n = NROT if name.startswith("Orb") else 1
    out = {"model": name, "orientations": n, "series": {}, "leak": {}, "series_repeat": {}, "leak_repeat": {}}
    for tag, rot in (("", rotations(n, 1)), ("_repeat", rotations(n, 2))):
        for (rx, b), g in G.items():
            s = [k for k in SUB if (k, 1) in g]; m = {k: energy(calc, g[k, 1]["z"], g[k, 1]["x"], rot) - energy(calc, g[k, 0]["z"], g[k, 0]["x"], rot) for k in s}; r = {k: g[k, 1]["E"] - g[k, 0]["E"] for k in s}
            out["series" + tag][f"{rx}|{b}"] = {"sub": s, "model": [round(m[k] - m["H"], 4) for k in s], "dft": [round(r[k] - r["H"], 4) for k in s]}
        for rx in ("ester", "diels_alder", "hydration"):
            g = G[rx, "phenyl"]
            for dist in (30.0, 100.0):
                v = {}
                for k in [None] + SUB:
                    e = []
                    for side in (0, 1):
                        z = list(g["H", side]["z"]); x = np.asarray(g["H", side]["x"])
                        if k is not None:
                            f = np.asarray(S[k]["x"]); f = f - f.mean(0)
                            z = z + list(S[k]["z"]); x = np.vstack([x, f + [x[:, 0].max() - f[:, 0].min() + dist, x[:, 1].mean(), x[:, 2].mean()]])
                        e.append(energy(calc, z, x, rot))
                    v[k] = e[1] - e[0]
                out["leak" + tag][f"{rx}|{dist:.0f}"] = {k: round(v[k] - v[None], 4) for k in SUB}
    out["minutes"] = round((time.time() - t0) / 60, 1); (HERE / "results").mkdir(exist_ok=True)
    (HERE / "results" / f"{name}.json").write_text(json.dumps(out)); print(f"done {name} ({out['minutes']} min)", flush=True)


if __name__ == "__main__":
    import torch
    DEV = "cuda" if torch.cuda.is_available() else "cpu"
    n = sys.argv[1]
    if (HERE / "results" / f"{n}.json").exists(): print("already finished:", n); sys.exit()
    main(n, MODELS[n]())
