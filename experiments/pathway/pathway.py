#!/usr/bin/env python3
"""Path analyzer: does a predicted effect of a bonded substituent travel through the molecule?

In AIMNet2 every charge step ends with   q_k = q0_k + f_k * m ,   m = (Q - sum q0) / sum f .
The number m (two numbers in the NSE models) is the same for all atoms of the system. It is the only way by
which an atom can learn about atoms beyond its message-passing range, apart from the explicit Coulomb and
dispersion terms. If m is held at the same value in all molecules of a comparison, it carries no information about
the substituent or the state of the reaction, and only the influence that travels through the molecule remains.

    total   = effect of the unmodified model
    through = effect with m held constant in all molecules of the series
    shared  = total - through

The weights and all other operations are unchanged. m is held at the mean of the reactant and the transition
structure of the unsubstituted compound (main choice, fixed before any result was known). Eight other choices
show how much the result depends on this. No training, no DFT."""
import json, os, random, sys, time, traceback
from pathlib import Path
import torch
import model_lib as L
HERE = Path(__file__).resolve().parent; UP = HERE.parent
KIND = [("repair2", "bar_protected"), ("repair3", "phys_only"), ("repair3", "phys_paired")]
STATE = {"mode": None, "i": 0, "m": [], "neutral": False}      # mode: None released | "record" | "fix"


def install():
    from aimnet import nbops, ops
    L.install(); released = ops.nse
    if getattr(released, "path", False): return
    def nse(Q, q, f, data, epsilon=1.0e-6):
        if STATE["mode"] is None: return released(Q, q, f, data, epsilon)
        if nbops.get_nb_mode(data) != 1: raise RuntimeError("unexpected neighbour format")
        if STATE["mode"] == "record":
            STATE["m"].append(((Q - nbops.mol_sum(q, data)) / (nbops.mol_sum(f, data) + epsilon)).detach().clone())
            return released(Q, q, f, data, epsilon)
        m = STATE["m"][STATE["i"]]; STATE["i"] += 1; data["_dQ"] = Q - nbops.mol_sum(q, data)
        return q + f * m[data["mol_idx"].to(torch.long)]
    nse.path = True; nse.local = True; ops.nse = nse


def neutralise(module, args):
    """With m held constant a molecule is not exactly neutral. Before the energy terms (Coulomb), spread the small
    remainder evenly over its atoms. Used only as one of the alternative choices."""
    if not STATE["neutral"]: return
    from aimnet import nbops
    d = args[0]; q = d["charges"]; i = d["mol_idx"].to(torch.long); one = torch.ones_like(q)
    if nbops.is_input_padded(d): one[-1] = 0.0
    d["charges"] = q + one * ((d["charge"] - nbops.mol_sum(q, d)) / nbops.mol_sum(one, d))[i]


def energies(M, mols, mode=None, m=None, neutral=False):
    """Energies (kcal/mol); mode 'record' also returns m for every charge step and molecule."""
    STATE.update(mode=mode, i=0, m=[] if mode == "record" else (m or []), neutral=neutral)
    if not getattr(M, "hooked", False):
        for x in M.net.outputs.children(): x.register_forward_pre_hook(neutralise)
        M.hooked = True
    try:
        with torch.no_grad(): e = M(mols).cpu().tolist()
        if mode == "fix" and STATE["i"] != len(m): raise RuntimeError("number of charge steps differs")
        return (e, STATE["m"]) if mode == "record" else e
    finally: STATE.update(mode=None, neutral=False)


def effects(e, mols):
    s, c = L.contrasts(e, mols); return {a: round(b, 4) for a, b in zip(s, c)}


def series(M, mols):
    """All substituent effects of one reaction and bridge, relative to H."""
    e, m = energies(M, mols, "record"); at = {(x["sub"], x["side"]): i for i, x in enumerate(mols)}; n = len(mols)
    same = energies(M, mols, "fix", m)                               # every molecule with its own m: nothing may change
    check = max(abs(a - b) for a, b in zip(effects(same, mols).values(), effects(e, mols).values()))
    hold = lambda idx: [x[idx].mean(0, keepdim=True).expand(n, -1) for x in m]
    choice = {"main": hold([at["H", 0], at["H", 1]]), "H reactant": hold([at["H", 0]]), "H transition": hold([at["H", 1]])}
    for s in ("NO2", "NMe2"):
        if (s, 0) in at: choice[f"{s} reactant"], choice[f"{s} transition"] = hold([at[s, 0]]), hold([at[s, 1]])
    # only the identity of the substituent is hidden, the state of the reaction remains visible
    choice["substituent only"] = [x[[at["H", q["side"]] for q in mols]] for x in m]
    r = {"total": effects(e, mols), "check": check, "through": {k: effects(energies(M, mols, "fix", v), mols) for k, v in choice.items()}}
    r["through"]["neutral"] = effects(energies(M, mols, "fix", choice["main"], True), mols)
    r["m"] = {f"{s}|{d}": [round(float(v), 6) for x in m for v in x[i].reshape(-1)] for (s, d), i in at.items()}
    return r


def distant(M, pair, d=100.0):
    """The same analysis for a substituted benzene 100 A away; the true effect is zero."""
    mols = L.far_pairs(pair, L.SPECT["train"], random.Random(5), d, d); names = list(L.SPECT["train"])
    change = lambda e: {k: round(e[2 * i + 3] - e[2 * i + 2] - e[1] + e[0], 4) for i, k in enumerate(names)}
    e, m = energies(M, mols, "record"); hold = [x[[0, 1]].mean(0, keepdim=True).expand(len(mols), -1) for x in m]
    return {"total": change(e), "through": change(energies(M, mols, "fix", hold))}


def analyse(M, G, T):
    out = {}
    for D in (G, T):
        for (rx, b), mols in D.items():
            if rx not in ("barrier", "barrier_new", "da_endo", "barrier_relaxed_core", "ester_relaxed"): continue
            if not {("H", 0), ("H", 1)} <= {(x["sub"], x["side"]) for x in mols}: continue
            out[f"{rx}|{b}"] = series(M, mols)
    out["distant"] = {"ester": distant(M, L.h_pair(G, ("barrier", "phenyl"))), "da": distant(M, L.h_pair(T, ("da_endo", "phenyl")))}
    return out


def verify(ck, r, known):
    """Stop if the unmodified model does not reproduce the stored results or if the algebra is wrong."""
    c = max(v["check"] for k, v in r.items() if k != "distant")
    if c > 0.02: raise RuntimeError(f"{ck}: replacing m by itself changed an effect by {c:.4f} kcal/mol")
    span = lambda t: t["NO2"] - t["NMe2"]; w = 0.0
    if known:
        for k, v in known.items():
            now = span(r["distant"][k.split("|")[1]]["total"]) if k.startswith("false|") else span(r[k]["total"]); w = max(w, abs(now - v))
        if w > 0.05: raise RuntimeError(f"{ck}: differs from the stored results by {w:.3f} kcal/mol")
    return c, w


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2); (HERE / "results").mkdir(exist_ok=True)
    known = json.loads((HERE / "data" / "known.json").read_text()) if "REPAIR_TEST_MODEL" not in os.environ else {}
    _, G = L.load(); T = {}
    for d in json.loads((HERE / "data" / "transfer.json").read_text()): T.setdefault((d["reaction"], d["bridge"]), []).append(d)
    for r, a in KIND: print(f"{r}/{a}: {len(list((UP / r / 'models').glob(f'*__{a}__seed*.pt')))} of 36 trained models found", flush=True)
    install(); bad = 0
    for ck in (sys.argv[1:] or L.CKPT):
        try:
            jobs = [("released", None)] + [(f"{a}_seed{s}", UP / r / "models" / f"{ck}__{a}__seed{s}.pt") for r, a in KIND for s in (1, 2, 3)]
            jobs = [(t, f) for t, f in jobs if not (HERE / "results" / f"{ck}__{t}.json").exists() and (f is None or f.exists())]
            if not jobs: continue
            M = L.Model(ck, dev); install(); t0 = time.time()
            for tag, f in jobs:
                M.reset(); L.LENGTH[0] = None
                if f is not None:
                    P = torch.load(f, map_location=dev, weights_only=True); assert len(P) == len(M.pars)
                    with torch.no_grad(): [p.copy_(w) for p, w in zip(M.pars, P)]
                r = analyse(M, G, T); c, w = verify(ck, r, known.get(ck) if f is None else None)
                out = HERE / "results" / f"{ck}__{tag}.json"; tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(out)
                if f is None: print(f"  {ck}: reproduces the stored results within {w:.3f} kcal/mol, algebra within {c:.4f}", flush=True)
            print(f"{time.strftime('%H:%M:%S')} done   {ck}, {len(jobs)} models, {(time.time() - t0) / 60:.1f} min", flush=True)
        except Exception: bad += 1; print(f"FAILED {ck}\n{traceback.format_exc()}", flush=True)
    print("FINISHED" if not bad else f"FINISHED WITH {bad} FAILED CHECKPOINTS", flush=True)
if __name__ == "__main__": main()
