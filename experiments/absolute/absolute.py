#!/usr/bin/env python3
"""Full barriers (kcal/mol) of the unsubstituted reactions for released and repaired AIMNet2 models, against DFT.
Same atoms on both sides of each reaction, so no constant per element can hide or fake a change. No training."""
import json, sys, traceback
from pathlib import Path
import torch
import model_lib as L
HERE = Path(__file__).resolve().parent; UP = HERE.parent
KIND = [("repair2", "bar_protected"), ("repair3", "phys_only"), ("repair3", "phys_paired"), ("repair4", "paired-4")]


def main():
    dev = "cuda:0" if torch.cuda.is_available() else "cpu"; D = json.loads((HERE / "data" / "absolute.json").read_text()); S, R = D["structures"], D["reactions"]; n = list(S); res = {}
    dft = {k: S[t]["E"] - S[a]["E"] - S[b]["E"] for k, (t, a, b) in R.items()}
    for ck in (sys.argv[1:] or L.CKPT):
        try:
            M = L.Model(ck, dev); jobs = [("released", None, None)] + [(f"{r}/{a}", UP / r / "models" / f"{ck}__{a}__seed{s}.pt", L.length(a) if r == "repair4" else None) for r, a in KIND for s in (1, 2, 3)]
            for tag, f, l in jobs:
                if f is not None and not f.exists(): print("missing", f.name); continue
                M.reset(); L.LENGTH[0] = l
                if f is not None:
                    P = torch.load(f, map_location=dev, weights_only=True); assert len(P) == len(M.pars)
                    with torch.no_grad(): [p.copy_(w) for p, w in zip(M.pars, P)]
                with torch.no_grad(): e = dict(zip(n, M([S[k] for k in n]).cpu().tolist()))
                res.setdefault(tag, []).append({"checkpoint": ck, **{k: round(e[t] - e[a] - e[b], 3) for k, (t, a, b) in R.items()}})
            print("done", ck, flush=True)
        except Exception: print(f"FAILED {ck}\n{traceback.format_exc()}", flush=True)
    (HERE / "absolute.json").write_text(json.dumps({"dft": dft, "models": res}))
    print(f"\nBarrier: mean over models, and mean absolute error against DFT\n{'':24s}{'DFT':>8s}" + "".join(f"{t:>24s}" for t in res))
    for k in R: print(f"{k:24s}{dft[k]:8.2f}" + "".join(f"{sum(r[k] for r in v) / len(v):16.2f}{sum(abs(r[k] - dft[k]) for r in v) / len(v):8.2f}" for v in res.values()))
if __name__ == "__main__": main()
