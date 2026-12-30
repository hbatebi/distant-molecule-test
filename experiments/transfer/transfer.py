#!/usr/bin/env python3
"""Do the repaired models still work for a reaction they were never trained on?

Diels-Alder reaction of 2-arylfurans with maleic anhydride: electron-poor substituents should RAISE this
barrier, while they lower the ester barrier used in training. A model that only learned "NO2 lowers the
barrier" gets the sign wrong. Also evaluated: fully relaxed biphenyl esters, and the change of both
barriers caused by a substituted benzene 100 A away (true value 0). No training takes place here."""
import json, random, sys, time, traceback
from pathlib import Path
import torch
import model_lib as L
HERE = Path(__file__).resolve().parent; UP = HERE.parent
KIND = [("repair2", "bar_protected"), ("repair3", "phys_only"), ("repair3", "phys_paired"), ("repair4", "paired-4")]


def analyse(M, T, G):
    out = {}
    for (rx, b), mols in T.items():
        with torch.no_grad(): e = M(mols).cpu().tolist()
        s, c = L.contrasts(e, mols); d = {(m["sub"], m["side"]): v for v, m in zip(e, mols)}
        out[f"{rx}|{b}"] = {"sub": s, "model": [round(v, 4) for v in c], "H_reaction": d["H", 1] - d["H", 0]}
    out["leak"] = {}
    for name, g, k in (("ester", G, ("barrier", "phenyl")), ("da", T, ("da_endo", "phenyl"))):
        with torch.no_grad(): e = M(L.far_pairs(L.h_pair(g, k), L.SPECT["train"], random.Random(5), 100.0, 100.0)).cpu().tolist()
        out["leak"][name] = {n: round(e[2 * i + 3] - e[2 * i + 2] - e[1] + e[0], 4) for i, n in enumerate(L.SPECT["train"])}
    return out


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"; torch.set_num_threads(2); (HERE / "results").mkdir(exist_ok=True)
    _, G = L.load(); T = {}
    for d in json.loads((HERE / "data" / "transfer.json").read_text()): T.setdefault((d["reaction"], d["bridge"]), []).append(d)
    for r, a in KIND: print(f"{r}/{a}: {len(list((UP / r / 'models').glob(f'*__{a}__seed*.pt')))} of 36 models found", flush=True)
    for ck in (sys.argv[1:] or L.CKPT):
        try:
            M = L.Model(ck, dev)
            jobs = [("released", None, None)] + [(f"local-{int(l)}", None, l) for l in (2.0, 4.0, 8.0)]
            jobs += [(f"{r}_{a}_seed{s}", UP / r / "models" / f"{ck}__{a}__seed{s}.pt", L.length(a) if r == "repair4" else None) for r, a in KIND for s in (1, 2, 3)]
            for tag, f, l in jobs:
                out = HERE / "results" / f"{ck}__{tag}.json"
                if out.exists() or (f is not None and not f.exists()): continue
                M.reset(); L.LENGTH[0] = l
                if f is not None:
                    P = torch.load(f, map_location=dev, weights_only=True); assert len(P) == len(M.pars)
                    with torch.no_grad(): [p.copy_(w) for p, w in zip(M.pars, P)]
                r = analyse(M, T, G); tmp = out.with_suffix(".tmp"); tmp.write_text(json.dumps(r)); tmp.replace(out)
            print(f"{time.strftime('%H:%M:%S')} done   {ck}", flush=True)
        except Exception: print(f"FAILED {ck}\n{traceback.format_exc()}", flush=True)
if __name__ == "__main__": main()
