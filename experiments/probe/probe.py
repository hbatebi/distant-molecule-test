#!/usr/bin/env python3
"""Where does AIMNet2 lose, or invent, the remote substituent effect?

1  spectator   A substituted benzene is placed far away from the reacting molecule. In reality the barrier
               cannot depend on it. Any dependence is caused by the balancing of charge over all atoms.
2  frozen      The remote-substituent series is repeated while the global charge correction of every
               molecule is replaced by that of the X = H molecule. The difference to the normal
               result is what travels through the global path; the rest travels atom by atom.
3  parts       Energy per atom, atomic charges and the global correction are stored for each structure.
Released checkpoints and, if ../repair2/models exists, the repaired ones are analysed."""
import json, os, sys, time, traceback
from pathlib import Path
import numpy as np
import torch
import model_lib as L
from aimnet import nbops, ops
HERE = Path(__file__).resolve().parent; KCAL = L.KCAL; ORIG = ops.nse
SUBS = ["NMe2", "OMe", "H", "CN", "NO2"]; DIST = [6.0, 10.0, 20.0, 50.0, 100.0, 200.0]


class Global:
    """Replacement of the charge balancing step that can record or freeze the global correction."""
    def __init__(self): self.rec, self.ref, self.index, self.on, self.k = [], None, None, (), 0
    def start(self, ref=None, index=None, on=()): self.rec, self.ref, self.index, self.on, self.k = [], ref, index, on, 0
    def __call__(self, Q, q, f, data, epsilon=1.0e-6):
        lam = (Q - nbops.mol_sum(q, data)) / (nbops.mol_sum(f, data) + epsilon); data["_dQ"] = Q - nbops.mol_sum(q, data)
        self.rec.append(lam.detach().clone()); p = self.k; self.k += 1
        if p in self.on: lam = self.ref[p][self.index]
        return q + f * lam[data["mol_idx"].to(torch.long)]


G = Global()


def call(M, mols, **kw):
    """Energies (kcal/mol), NN energy per atom, charges, global corrections."""
    atom = {}
    h = M.net.outputs["energy_mlp"].register_forward_hook(lambda m, i, o: atom.__setitem__("e", o["energy"].detach().clone()))
    n = [len(m["z"]) for m in mols]; dev = M.dev
    x = {"coord": torch.tensor(np.concatenate([np.asarray(m["x"]) for m in mols]), dtype=torch.float32, device=dev),
         "numbers": torch.tensor(np.concatenate([m["z"] for m in mols]), device=dev),
         "charge": torch.tensor([float(m["charge"]) for m in mols], device=dev), "mult": torch.ones(len(mols), device=dev),
         "mol_idx": torch.repeat_interleave(torch.arange(len(mols), device=dev), torch.tensor(n, device=dev))}
    G.start(**kw); ops.nse = G
    try:
        with torch.no_grad(): o = M.calc(x, forces=False)
    finally: ops.nse = ORIG; h.remove()
    s = np.cumsum([0] + n); ea = atom["e"].double().cpu().numpy() * KCAL; q = o["charges"].double().cpu().numpy()
    return (o["energy"].double().reshape(-1).cpu().numpy() * KCAL, [ea[a:b] for a, b in zip(s, s[1:])], [q[a:b] for a, b in zip(s, s[1:])],
            [r.double().cpu().numpy()[:len(mols)] for r in G.rec], [r for r in G.rec])


def rel(e, mols):
    r = {(m["sub"], m["side"]): v for m, v in zip(mols, e)}; sub = [s for s in ["NMe2", "OMe", "Me", "CN", "NO2"] if (s, 1) in r]
    return {s: float(r[s, 1] - r[s, 0] - r["H", 1] + r["H", 0]) for s in sub}


def analyse(M, groups, spect, charged):
    out = {"spectator": {}, "series": {}}
    # 0  the replacement must reproduce the original step exactly
    g = groups["barrier", "biphenyl"]; a = call(M, g)[0]
    with torch.no_grad(): b = M(g).cpu().numpy()
    out["check"] = float(np.abs(a - b).max())
    if out["check"] > 0.02: raise RuntimeError(f"replacement differs from the original by {out['check']:.3f} kcal/mol")
    # 1  spectator molecule far away
    systems = {"barrier": [m for m in groups["barrier", "phenyl"] if m["sub"] == "H"], "hydration": [m for m in groups["hydration", "phenyl"] if m["sub"] == "H"]}
    if charged: systems["acidity"] = [m for m in groups["acidity", "phenyl"] if m["sub"] == "H"]
    for name, pair in systems.items():
        pair = sorted(pair, key=lambda m: m["side"]); rows = {}
        alone = call(M, pair)[0]; rows["alone"] = float(alone[1] - alone[0])
        for d in DIST:
            mols = []
            for s in SUBS:
                f = np.asarray(spect[s]["x"]); f = f - f.mean(0)
                for m in pair:
                    x = np.asarray(m["x"]); shift = np.array([x[:, 0].max() - f[:, 0].min() + d, *x.mean(0)[1:]])
                    mols.append(dict(z=m["z"] + spect[s]["z"], x=np.vstack([x, f + shift]), charge=m["charge"], sub=s, side=m["side"]))
            e, _, q, _, _ = call(M, mols); k = [len(pair[m["side"]]["z"]) for m in mols]
            rows[str(d)] = {"reaction": {s: float(e[2 * i + 1] - e[2 * i]) for i, s in enumerate(SUBS)},
                            "charge_on_reactant": {s: [float(q[2 * i + j][:k[2 * i + j]].sum()) for j in (0, 1)] for i, s in enumerate(SUBS)}}
        out["spectator"][name] = rows
    # 2 and 3  remote-substituent series
    for (rx, br), mols in groups.items():
        if rx in ("unrelated", "barrier_relaxed_core") or (rx == "acidity" and not charged): continue
        e, ea, q, lam, raw = call(M, mols); npass = len(raw)
        h = {m["side"]: i for i, m in enumerate(mols) if m["sub"] == "H"}; idx = torch.tensor([h[m["side"]] for m in mols], device=M.dev)
        r = {"full": rel(e, mols), "nn_only": rel([v.sum() for v in ea], mols)}
        r["global_frozen"] = rel(call(M, mols, ref=raw, index=idx, on=tuple(range(npass)))[0], mols)
        for p in range(npass): r[f"global_frozen_step{p + 1}"] = rel(call(M, mols, ref=raw, index=idx, on=(p,))[0], mols)
        if mols[0]["E"] is not None: r["dft"] = rel([m["E"] for m in mols], mols)
        r["atoms"] = {f"{m['sub']}|{m['side']}": {"e": np.round(ea[i], 4).tolist(), "q": np.round(q[i], 5).tolist(),
                                                 "lam": [np.round(l[i], 6).tolist() for l in lam]} for i, m in enumerate(mols)}
        out["series"][f"{rx}|{br}"] = r
    return out


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(4); (HERE / "results").mkdir(exist_ok=True)
    _, groups = L.load(); spect = json.loads((HERE / "data" / "spectators.json").read_text()); rep = HERE.parent / "repair2" / "models"
    print(f"device {dev}; repaired models {'found' if rep.exists() else 'not found, only released ones are analysed'}", flush=True)
    for ck in (sys.argv[1:] or L.CKPT):
        try:
            M = L.Model(ck, dev); charged = "rxn" not in ck
            jobs = [("released", None)] + [(f"{arm}_seed{s}", rep / f"{ck}__{arm}__seed{s}.pt") for arm in ("bar_protected", "bar_paired") for s in (1, 2, 3)]
            for tag, f in jobs:
                out = HERE / "results" / f"{ck}__{tag}.json"
                if out.exists() or (f is not None and not f.exists()): continue
                t0 = time.time(); M.reset()
                if f is not None:
                    P = torch.load(f, map_location=dev, weights_only=True); assert len(P) == len(M.pars)
                    with torch.no_grad(): [p.copy_(w) for p, w in zip(M.pars, P)]
                r = analyse(M, groups, spect, charged); tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(out)
                print(f"done   {out.stem} ({time.time() - t0:.0f} s)", flush=True)
        except Exception: print(f"FAILED {ck}\n{traceback.format_exc()}", flush=True)
if __name__ == "__main__": main()
