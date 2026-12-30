"""Local charge correction for AIMNet2 (aimnet 0.2.6).

Released step:  the surplus charge of the molecule is shared by all atoms, however far away it arises.
Local step:     the surplus of atom j goes to the atoms near j, with weight f_k exp(-r_jk / length).
The total charge stays exact, and for a very long length the released step returns.

    from local_charge import load
    calc = load("aimnet2-rxn_0", "models/aimnet2-rxn_0__paired-4__seed1.pt", length=4.0)

For neutral closed-shell molecules only. Do not use it for ions: their total charge is still shared by the whole
system, and errors from distant molecules become larger than in the released models.
All atom pairs are evaluated, so memory grows with the square of the number of atoms.
"""
import warnings

_length = [None]          # None: released step


def _install():
    import torch
    from aimnet import nbops, ops
    if getattr(ops.nse, "local", False): return
    released = ops.nse

    def nse(Q, q, f, data, epsilon=1.0e-6):
        if _length[0] is None: return released(Q, q, f, data, epsilon)
        if nbops.get_nb_mode(data) != 1: raise RuntimeError("unexpected neighbour format")
        m = data["mol_idx"].to(torch.long); x = data["coord"]; data["_dQ"] = Q - nbops.mol_sum(q, data)
        d2 = ((x[:, None] - x[None]) ** 2).sum(-1); near = m[:, None] == m[None]
        eye = d2 < 1e-8
        r = torch.where(eye, torch.zeros_like(d2), torch.sqrt(torch.where(eye, torch.ones_like(d2), d2)))
        w = torch.where(near, torch.exp(-r / _length[0]), torch.zeros_like(r))
        give = q / (w @ f + epsilon)
        return q - f * (w @ give) + f * (Q / (nbops.mol_sum(f, data) + epsilon))[m]

    nse.local = True; ops.nse = nse


class LocalAIMNet2:
    """Energies (eV) and forces (eV/A) with the local step; call with atomic numbers and positions."""
    def __init__(self, name, weights=None, length=4.0, device="cpu"):
        import torch
        from aimnet.calculators import AIMNet2Calculator
        _install(); self.length, self.t, self.dev = length, torch, device
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            self.calc = AIMNet2Calculator(name, needs_dispersion=False if "rxn" in str(name) else None, device=device, train=True)
        if weights is not None:
            fixed = lambda n: "shift" in n or "afv" in n or n.startswith("aev.")
            pars = [(n, p) for n, p in self.calc.model.named_parameters() if not fixed(n)]
            new = torch.load(weights, map_location=device, weights_only=True)
            if [p.shape for _, p in pars] != [q.shape for q in new]: raise ValueError(f"{weights} does not belong to {name}")
            with torch.no_grad():
                for (_, p), q in zip(pars, new): p.copy_(q)

    def __call__(self, numbers, positions, charge=0.0):
        if charge: warnings.warn("The local charge correction is not reliable for ions: distant molecules can change the energy by more than 10 kcal/mol.")
        t = self.t; n = len(numbers); _length[0] = self.length
        try:
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                o = self.calc({"coord": t.as_tensor(positions, dtype=t.float32, device=self.dev), "numbers": t.as_tensor(list(map(int, numbers)), device=self.dev),
                               "charge": t.tensor([float(charge)], device=self.dev), "mult": t.ones(1, device=self.dev),
                               "mol_idx": t.zeros(n, dtype=t.long, device=self.dev)}, forces=True)
        finally: _length[0] = None
        return float(o["energy"].detach().double().reshape(-1)[0]), o["forces"].detach().cpu().numpy().reshape(-1, 3)


def load(name, weights=None, length=4.0, device="cpu"):
    """ASE calculator. length=None gives the released step."""
    from ase.calculators.calculator import Calculator, all_changes
    model = LocalAIMNet2(name, weights, length, device)

    class ASELocal(Calculator):
        implemented_properties = ["energy", "forces"]
        def calculate(self, atoms=None, properties=("energy",), system_changes=all_changes):
            super().calculate(atoms, properties, system_changes)
            e, f = model(self.atoms.numbers, self.atoms.positions, self.atoms.info.get("charge", 0))
            self.results = {"energy": e, "forces": f}
    return ASELocal()
