#!/usr/bin/env python3
"""Third round of the AIMNet2 repair: with a physical constraint.

The probe showed that the energy of a reaction depends on a molecule 100 A away, and that the
earlier repairs used this unphysical path. Here every training step also demands that a distant
substituted benzene does not change the reaction energy. This needs no reference data.

  phys_only      only this constraint, no DFT value at all
  phys_paired    the constraint plus the DFT data of round two, one bridge hidden or none
  phys_shuffled  negative control: constraint plus permuted substituent labels, biphenyl hidden

After training, the influence of distant molecules is measured with the training spectators and
with two groups never used in training: seven small molecules, and substituted biphenyls and
stilbenes, which resemble the far end of the hidden molecules."""
import argparse, contextlib, io, json, math, os, random, sys, time, traceback, warnings
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
KCAL = 23.060548
LONG = ["biphenyl", "stilbene", "terphenyl"]
SHORT = ["phenyl", "CH2CH2", "cinnamyl"]
PLAN = [("phys_only", "none")] + [("phys_paired", t) for t in ("none", "biphenyl", "stilbene", "terphenyl")] + [("phys_shuffled", "biphenyl")]
CKPT = [f"aimnet2-{f}_{i}" for f in ("rxn", "nse", "wb97m-d3") for i in range(4)]
LR = [3e-5, 1e-4, 3e-4]
STEPS, EVERY = int(os.environ.get("REPAIR_TEST_STEPS", 300)), 20
W_PAIR, W_FORCE, W_KEEP, W_FAR = 10.0, 1.0, 1.0, 10.0
SPECT = json.loads((HERE / "data" / "spectators.json").read_text())


def load():
    D = json.loads((HERE / "data" / "data.json").read_text()); G = {}
    for d in D: G.setdefault((d["reaction"], d["bridge"]), []).append(d)
    return D, G


class Model:
    """One checkpoint; energies in kcal/mol, forces in kcal/mol/A."""
    def __init__(self, name, device):
        import torch
        from aimnet.calculators import AIMNet2Calculator
        self.t = torch; self.dev = device
        src = os.environ.get("REPAIR_TEST_MODEL", name)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.calc = AIMNet2Calculator(src, needs_dispersion=False if "rxn" in name else None, device=device, train=True)
        self.net = self.calc.model
        for p in self.net.parameters(): p.requires_grad_(p.is_floating_point())
        # atomic reference energies stay fixed; a separate shift per element absorbs offsets
        fixed = lambda n: "shift" in n or "afv" in n or n.startswith("aev.")
        self.pars = [p for n, p in self.net.named_parameters() if not fixed(n)]
        for n, p in self.net.named_parameters():
            if fixed(n): p.requires_grad_(False)
        self.ref = [p.detach().clone() for p in self.pars]

    def reset(self):
        with self.t.no_grad():
            for p, r in zip(self.pars, self.ref): p.copy_(r)

    def __call__(self, mols, forces=False):
        t = self.t; n = [len(m["z"]) for m in mols]
        x = {"coord": t.tensor(np.concatenate([np.asarray(m["x"]) for m in mols]), dtype=t.float32, device=self.dev),
             "numbers": t.tensor(np.concatenate([m["z"] for m in mols]), device=self.dev),
             "charge": t.tensor([float(m["charge"]) for m in mols], device=self.dev),
             "mult": t.ones(len(mols), device=self.dev),
             "mol_idx": t.repeat_interleave(t.arange(len(mols), device=self.dev), t.tensor(n, device=self.dev))}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore"); o = self.calc(x, forces=forces)
        e = o["energy"].double().reshape(-1) * KCAL
        return (e, o["forces"].reshape(-1, 3) * KCAL) if forces else e


def contrasts(e, mols):
    """Reaction energy of each substituent relative to H. e: list or tensor in the order of mols."""
    r = {}
    for v, m in zip(e, mols): r[m["sub"], m["side"]] = v
    s = sorted({m["sub"] for m in mols} - {"H"}); d = {k: r[k, 1] - r[k, 0] for k in s + ["H"]}
    return s, [d[k] - d["H"] for k in s]


def counts(mols, els): return np.array([[m["z"].count(z) for z in els] for m in mols], float)


def evaluate(M, G, charged):
    """X-versus-H differences for all labelled groups, without gradients."""
    out = {}
    for (rx, b), mols in G.items():
        if rx == "unrelated" or (rx == "acidity" and not charged): continue
        with M.t.no_grad(): e = M(mols).cpu().tolist()
        s, c = contrasts(e, mols); r = {"sub": s, "model": [round(v, 4) for v in c]}
        if mols[0]["E"] is not None: r["dft"] = [round(v, 4) for v in contrasts([m["E"] for m in mols], mols)[1]]
        d = {(m["sub"], m["side"]): v for v, m in zip(e, mols)}; r["H_reaction"] = d["H", 1] - d["H", 0]
        out[f"{rx}|{b}"] = r
    return out


def error(ev, keys):
    v = [abs(a - b) for k in keys for a, b in zip(ev[k]["model"], ev[k]["dft"])]; return float(np.mean(v))


def groups(arm, exclude):
    k = [("hydration", b) for b in SHORT + LONG if b not in exclude]
    if arm.startswith("phys"): k += [("barrier", b) for b in ["phenyl"] + LONG if b not in exclude]
    return k


def far_pairs(pair, spect, rng, dmin, dmax):
    """The two states of a reaction (X = H) with each spectator placed far away, and alone first."""
    out = [dict(m) for m in pair]; u = np.array([rng.gauss(0, 1) for _ in range(3)]); u /= np.linalg.norm(u); d = rng.uniform(dmin, dmax)
    for s in spect.values():
        f = np.asarray(s["x"]); f = f - f.mean(0)
        for m in pair:
            x = np.asarray(m["x"]); c = x.mean(0); r = np.linalg.norm(x - c, axis=1).max() + np.linalg.norm(f, axis=1).max()
            out.append(dict(z=m["z"] + s["z"], x=np.vstack([x, f + c + u * (r + d)]), charge=m["charge"]))
    return out


def h_pair(G, k): return sorted((m for m in G[k] if m["sub"] == "H"), key=lambda m: m["side"])


def leak(M, G, charged, spect, d=100.0):
    """Change of a reaction energy caused by a spectator at distance d; the true value is zero."""
    r = {}
    for k in [("barrier", "phenyl"), ("barrier", "biphenyl"), ("hydration", "phenyl")] + ([("acidity", "phenyl")] if charged else []):
        with M.t.no_grad(): e = M(far_pairs(h_pair(G, k), spect, random.Random(5), d, d)).tolist()
        r["|".join(k)] = {n: round(e[2 * i + 3] - e[2 * i + 2] - e[1] + e[0], 4) for i, n in enumerate(spect)}
    return r


def reaction_H(e, mols):
    r = {m["side"]: v for v, m in zip(e, mols) if m["sub"] == "H"}; return r[1] - r[0]


def fit(M, G, keys, arm, lr, steps, seed, watch=None, charged=False):
    """Train from the released weights. Returns the validation curve if watch is given."""
    t = M.t; M.reset(); rng = random.Random(seed); paired = arm != "phys_only"
    sets = {k: [dict(m) for m in G[k]] for k in keys}
    if arm == "phys_shuffled":   # permute which substituent carries which DFT reaction energy, H included
        for k, mols in sets.items():
            r = {(m["sub"], m["side"]): m["E"] for m in mols}; s = sorted({m["sub"] for m in mols}); p = s[:]
            while any(a == b for a, b in zip(s, p)): rng.shuffle(p)
            to = dict(zip(s, p))
            for m in mols:
                if m["side"] == 1: m["E"] = r[m["sub"], 0] + r[to[m["sub"]], 1] - r[to[m["sub"]], 0]
    allm = [m for k in keys for m in sets[k]]; els = sorted({z for m in allm for z in m["z"]})
    e0, f0 = [], {}
    for k in keys:
        e, f = M(sets[k], forces=True); e0 += e.detach().cpu().tolist(); f0[k] = f.detach()
    keep = {}
    if arm in ("phys_paired", "phys_only"):
        old = [("acidity", b) for b in SHORT] if charged else []
        for k in keys + old:
            with t.no_grad(): keep[k] = M(G[k]).tolist()
    C = counts(allm, els); res = np.array([m["E"] for m in allm]) - np.array(e0)
    # constant per reaction and side keeps the offset between levels of theory out of the fit
    lab = sorted({(m["reaction"], m["side"]) for m in allm})
    C = np.hstack([C, [[float((m["reaction"], m["side"]) == l) for l in lab] for m in allm]])
    s = np.linalg.lstsq(C, res, rcond=None)[0]; shift = t.nn.Parameter(t.tensor(s - 0.0, device=M.dev))
    pos, i = {}, 0
    for k in keys: pos[k] = slice(i, i + len(sets[k])); i += len(sets[k])
    Ct = t.tensor(C, device=M.dev)
    opt = t.optim.Adam([{"params": M.pars, "lr": lr}, {"params": [shift], "lr": 1e-3}]); curve = []
    def check():
        v = []
        for k in watch:
            with t.no_grad(): e = M(G[k]).cpu().tolist()
            a, b = contrasts(e, G[k])[1], contrasts([m["E"] for m in G[k]], G[k])[1]; v += [abs(x - y) for x, y in zip(a, b)]
        return float(np.mean(v))
    if watch: curve.append((0, check()))   # released model, recorded for comparison but never selected
    for step in range(1, steps + 1):
        for g in opt.param_groups[:1]: g["lr"] = lr * min(1.0, step / 20) * 0.5 * (1 + math.cos(math.pi * step / (STEPS + 1)))
        opt.zero_grad(); pick = rng.sample(keys, min(3, len(keys)))
        for k in pick:
            mols = sets[k]; e, f = M(mols, forces=True)
            d = t.tensor([m["E"] for m in mols], device=M.dev, dtype=t.float64)
            r = e + Ct[pos[k]] @ shift - d; loss = (r ** 2).mean() if arm != "phys_only" else 0.0
            if paired:
                a, b = contrasts(list(e.unbind()), mols)[1], contrasts([m["E"] for m in mols], mols)[1]
                loss = loss + W_PAIR * sum((u - v) ** 2 for u, v in zip(a, b)) / len(a)
            loss = loss + W_FORCE * ((f - f0[k]) ** 2).mean()   # keep the shape of the surface
            if k in keep: loss = loss + W_KEEP * (reaction_H(list(e.unbind()), mols) - reaction_H(keep[k], mols)) ** 2
            (loss / len(pick)).backward()
        far = [k for k in keys if ("H", 1) in {(m["sub"], m["side"]) for m in sets[k]}] + ([("acidity", b) for b in SHORT] if charged else [])
        for k in rng.sample(far, 2):
            e = M(far_pairs(h_pair(G, k), SPECT["train"], rng, *((60.0, 150.0) if k[0] == "acidity" else (12.0, 60.0))))   # an ion and a dipole do interact below 60 A
            w = e[1::2] - e[::2]
            (W_FAR * ((w[1:] - w[0]) ** 2).mean()).backward()
        old = [k for k in keep if k[0] == "acidity"]
        if old:
            k = rng.choice(old); e = list(M(G[k]).unbind()); a, b = contrasts(e, G[k])[1], contrasts(keep[k], G[k])[1]
            ((W_PAIR if paired else 0.0) * sum((u - v) ** 2 for u, v in zip(a, b)) / len(a) / len(pick)
             + W_KEEP * (reaction_H(e, G[k]) - reaction_H(keep[k], G[k])) ** 2 / len(pick)).backward()
        t.nn.utils.clip_grad_norm_(M.pars, 10.0); opt.step()
        if not all(bool(t.isfinite(p).all()) for p in M.pars[:3]): raise FloatingPointError("training diverged")
        if watch and step % EVERY == 0:
            curve.append((step, check()))
    return curve


def drift(M, G, base):
    """Change caused by training: small unrelated molecules (after a shift per element) and forces."""
    mols = G["unrelated", "-"]
    e, f = M(mols, forces=True); e = np.array(e.detach().cpu().tolist()); f = f.detach().cpu().numpy()
    if base is None: return e, f
    els = sorted({z for m in mols for z in m["z"]}); C = counts(mols, els); d = e - base[0]
    d = d - C @ np.linalg.lstsq(C, d, rcond=None)[0]
    return {"energy_rms": float(np.sqrt((d ** 2).mean())), "force_rms": float(np.sqrt(((f - base[1]) ** 2).mean()))}


def run(ck, dev, arms, seeds, tasks):
    D, G = load(); charged = "rxn" not in ck; M = Model(ck, dev); base = drift(M, G, None)
    f = HERE / "results" / f"{ck}__released.json"
    ev = evaluate(M, G, charged)
    ref = json.loads((HERE / "data" / "laptop_reference.json").read_text()).get(ck)
    if ref and "REPAIR_TEST_MODEL" not in os.environ:   # same numbers as the earlier CPU evaluation?
        worst = max(abs(a - b) for k in ref for a, b in zip(ref[k], ev[k]["model"]))
        if worst > 0.05: raise RuntimeError(f"{ck}: differs from the laptop results by {worst:.3f} kcal/mol, stopping")
    if not f.exists(): f.write_text(json.dumps({**ev, "leak": {n: leak(M, G, charged, SPECT[n]) for n in SPECT}}))
    for test, arm in tasks:
        out = HERE / "results" / f"{ck}__{test}__{arm}.json"
        if out.exists(): continue
        t0 = time.time()
        try:
            if arm == "phys_only":     # nothing to select, no reference data: fixed settings
                rec = {"checkpoint": ck, "test": test, "arm": arm, "lr": 1e-4, "steps": STEPS, "runs": []}
                for seed in range(1, seeds + 1):
                    fit(M, G, groups(arm, {test}), arm, 1e-4, STEPS, seed, None, charged)
                    (HERE / "models").mkdir(exist_ok=True); M.t.save([p.detach().cpu() for p in M.pars], HERE / "models" / f"{ck}__{arm}__seed{seed}.pt")
                    rec["runs"].append({"seed": seed, "eval": evaluate(M, G, charged), "drift": drift(M, G, base), "leak": {n: leak(M, G, charged, SPECT[n]) for n in SPECT}})
                tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
                print(f"{time.strftime('%H:%M:%S')} done   {out.stem} ({(time.time() - t0) / 60:.1f} min)", flush=True); continue
            val = LONG[(LONG.index(test) + 1) % 3] if test in LONG else "stilbene"; kind = ["hydration"] + (["barrier"] if arm.startswith("phys") else [])
            watch = [(r, val) for r in kind]; scan = {}
            for lr in LR:
                try: scan[lr] = fit(M, G, groups(arm, {test, val}), arm, lr, STEPS, 0, watch, charged)
                except FloatingPointError: scan[lr] = []
            best = min((v, lr, st) for lr, c in scan.items() for st, v in c if st)
            rec = {"checkpoint": ck, "test": test, "arm": arm, "validation_bridge": val, "scan": {str(k): v for k, v in scan.items()},
                   "lr": best[1], "steps": best[2], "runs": []}
            for seed in range(1, seeds + 1):
                fit(M, G, groups(arm, {test}), arm, best[1], best[2], seed, None, charged)
                if test == "none":
                    (HERE / "models").mkdir(exist_ok=True)
                    M.t.save([p.detach().cpu() for p in M.pars], HERE / "models" / f"{ck}__{arm}__seed{seed}.pt")
                rec["runs"].append({"seed": seed, "eval": evaluate(M, G, charged), "drift": drift(M, G, base), "leak": {n: leak(M, G, charged, SPECT[n]) for n in SPECT}})
            tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(rec)); tmp.replace(out)
            print(f"{time.strftime('%H:%M:%S')} done   {out.stem} lr {best[1]} steps {best[2]} ({(time.time() - t0) / 60:.1f} min)", flush=True)
        except Exception:
            print(f"FAILED {out.stem}\n{traceback.format_exc()}", flush=True)


def worker(q, dev, seeds):
    os.environ.setdefault("OMP_NUM_THREADS", "2")
    import torch; torch.set_num_threads(2)
    while True:
        j = q.get()
        if j is None: return
        try: run(j[0], dev, None, seeds, j[1])
        except Exception: print(f"FAILED {j[0]}\n{traceback.format_exc()}", flush=True)


def main():
    p = argparse.ArgumentParser(); p.add_argument("--checkpoints", nargs="*", default=CKPT); p.add_argument("--plan", nargs="*", default=[f"{a}:{t}" for a, t in PLAN])
    p.add_argument("--seeds", type=int, default=3); p.add_argument("--device")
    p.add_argument("--per-gpu", type=int, default=4, help="processes sharing one GPU"); a = p.parse_args()
    (HERE / "results").mkdir(exist_ok=True)
    import torch, torch.multiprocessing as mp
    n = torch.cuda.device_count()
    if not n and a.device != "cpu": sys.exit("No GPU visible to PyTorch. Send me the output of nvidia-smi.")
    devs = ["cpu"] if a.device == "cpu" else [f"cuda:{i}" for i in range(n)] * a.per_gpu
    if n: print(f"{n} x {torch.cuda.get_device_name(0)}, torch {torch.__version__}, {len(devs)} workers", flush=True)
    jobs = [(c, [(t, r)]) for r, t in (x.split(":") for x in a.plan) for c in a.checkpoints if not (HERE / "results" / f"{c}__{t}__{r}.json").exists()]
    print(f"{len(jobs)} tasks to do", flush=True)
    if a.device == "cpu":
        for c, t in jobs: run(c, "cpu", None, a.seeds, t)
        return
    ctx = mp.get_context("spawn"); q = ctx.Queue(); [q.put(j) for j in jobs]; [q.put(None) for _ in devs]
    P = [ctx.Process(target=worker, args=(q, d, a.seeds)) for d in devs]; [x.start() for x in P]; [x.join() for x in P]
if __name__ == "__main__": main()
