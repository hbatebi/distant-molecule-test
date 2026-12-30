Cartesian coordinates in angstrom. The second line of each file gives the wB97M-D3(BJ)/def2-TZVPP energy in kcal/mol,
except in the folder optimized, where ORCA wrote the energy in hartree, and in distant_molecules, where it gives the formula only.

ester, diels_alder (endo), hydration, ester_relaxed: structures used for the comparison and the training, <bridge>_<X>_<state>.xyz
  ester/phenyl_*: esters without a bridge used in training only; the reacting center differs between the substituents
ester_direct_matched: esters without a bridge and with the same reacting center for all substituents (Tables S1 and S3)
diels_alder_exo: substituted exo transition structures (Table S2)
optimized: transition structures and reactants optimized with DFT
reactants: water dimer, maleic anhydride and 2-phenylfuran
distant_molecules: substituted benzenes of the distant-molecule test
