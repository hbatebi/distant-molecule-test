# Distant-molecule test

Can a molecule 100 Å away change a reaction barrier? It cannot, but several machine-learned
interatomic potentials predict that it does. This repository contains a short test for this error, a local
charge correction that removes it from AIMNet2, and all structures, DFT energies and model results of the study.

## Test your model

Any potential with an ASE calculator can be tested. No reference data and no training are needed.
`false_effect` needs four energies per reaction; `report` also compares the bonded substituents with DFT.

```python
from distant_molecule_test import report
report(calculator)            # rotations=24 for models that are not exactly rotation-invariant
```

The expected result is 0. As a check of the installation, MACE-POLAR-1-M gives −0.14 (ester) and
+0.86 kcal/mol (Diels–Alder), and MACE-OMOL gives 0.00 for both.

A result of zero does not show that a model is accurate. It can still transmit too little of a real substituent
effect through a molecule; `report` therefore also compares with DFT.

## AIMNet2 with a local charge correction

```python
from local_charge import load
calc = load("aimnet2-rxn_0", "models/aimnet2-rxn_0__paired-4__seed1.pt", length=4.0)
```

What to expect: the false effect is zero by construction and the substituent trends of the ester and
Diels–Alder series improve on average. **Absolute barriers do not improve**, and for the Diels–Alder reaction their
mean error is larger than for the released models. The models were tested for neutral closed-shell molecules in the
gas phase only. They are research models that show where an error comes from, not a general replacement for AIMNet2.

**Do not use these models for ions.** For the deprotonation of benzoic acid, a neutral molecule 100 Å away changed the
energy by about 10 kcal/mol on average, compared with about 2 kcal/mol for the released models, because the total charge
of an ion is still shared by the whole system. `local_charge.py` gives a warning if the charge is not zero.

## Contents

| Path | Content |
|---|---|
| `distant_molecule_test.py` | test for any ASE calculator |
| `local_charge.py` | local charge correction and loader for the trained weights |
| `data/` | structures and DFT energies (ωB97M-D3(BJ)/def2-TZVPP, kcal/mol) of the three reactions |
| `data/xyz/` | the same structures as xyz files, with the optimized transition structures and reactants |
| `data/additional_reference.json` | esters without a bridge and with identical reacting center, substituted exo transition structures, ωB97M-V energies |
| `analysis/measured_rates.py` | DFT and all models against published rate constants for the biphenyl ester |
| `analysis/dispersion.py` | D3 term of AIMNet2-rxn; turns the raw `results/absolute.json` into `results/absolute_corrected.json` |
| `analysis/mace_full_barriers.py` | full barriers of MACE-OMOL and MACE-POLAR-M, stored in `results/mace_full_barriers.json` |
| `experiments/families` | test of 24 released models, with the analysis plan written beforehand |
| `experiments/probe` | dependence on distance |
| `experiments/repair2` | training on DFT data |
| `experiments/repair3` | training with the condition that a distant molecule has no effect |
| `experiments/repair4` | training with the local charge correction |
| `experiments/transfer`, `experiments/absolute` | Diels–Alder reaction and full barriers |
| `experiments/repair` | first training round and environment used by the others |
| `results/` | output of every model and every training run |
| `models/` | weights trained with the local charge correction (36 files, about 320 MB) with checksums; weights of the other training versions are not included |

Each `experiments/*/summarize.py` reads the stored output in `results/` and prints the numbers of the study.
The training series contains esters without a bridge whose reacting centers differ between the substituents
(`ester/phenyl_*`); they were not used as reference for the direct substituent effect.

The job files in `experiments/` were written for one GPU cluster (Slurm) and need local changes.

## License and credit

Code: MIT. Structures, energies and results: CC BY 4.0. The trained weights are derived from the released AIMNet2 models
(MIT, https://github.com/isayevlab/aimnetcentral, see `THIRD_PARTY_NOTICES`); please cite the AIMNet2 publications as well.
