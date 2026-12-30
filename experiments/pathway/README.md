# Path analyzer for the AIMNet2 models

Question: does the predicted effect of a *bonded* substituent travel through the molecule, or through the charge
step that connects all atoms at once? Released weights, no training, no DFT.

Put this folder next to `repair`, `repair2`, `repair3` on Alex.

    python3 -m zipfile -e pathway.zip . && cd pathway
    sbatch pathway.job

Send back `pathway_results.tar.gz`. If the job stops early, submit it again; finished models are skipped.
The job first checks that it reproduces the stored results of each released model (within 0.05 kcal/mol).
If trained weights of `repair2` and `repair3` are found, they are analysed too. The released models alone are enough
for the main question.

## Method
Each charge step ends with q_k = q0_k + f_k m, with m = (Q - sum q0) / sum f. The number m is common to all atoms.
It is held at the same value in all molecules of a series, so it cannot carry information about the substituent.
through = effect with m held constant; shared = total - through.
Main choice of m: mean of reactant and transition structure of the unsubstituted compound.
Eight other choices are reported. One of them removes the small net charge that arises when m is held constant.
For a molecule 100 A away `through` must be close to zero; what remains is the Coulomb energy of small net charges and
decays as 1/distance.

## Analysis plan, written on 30 December 2026 before the analysis was run on any real model
Known at this time: the false effects and errors of all models, and that replacing the charge step by the local version
(4 A) without training increased the mean error for ester (NO2 minus NMe2) from 0.73 to 0.89 and for the Diels-Alder
reaction from 0.51 to 0.81 kcal/mol. A clear reduction of the error by holding m constant is therefore NOT predicted.

A. Over the 12 released models the shared part of the ester effect correlates with the false effect (r at least 0.70).
B. With m held constant, the correlation between error and false effect falls to half or less.
C. Reported without a criterion: shared part against signed error.
D. The range of the shared part over the choices of m is below half of its mean size. Otherwise the split is ambiguous
   and is not used, whatever A and B give.
The claim "the false path acts within bonded molecules" is made only if A, B and D hold for the ester. The
Diels-Alder reaction is reported with the same numbers. The outcome is reported in the paper or its Supporting
Information in either case. The 12 models belong to three families and are not independent.

Second question: how much of the improvement by further training on DFT data comes from the shared part?

## Result, added after the run on 30 December 2026
A was met (r = 0.95 for both reactions). B was met for the ester (0.91 to -0.15) but not for the Diels-Alder reaction (0.90 to -0.95).
D was not met (range 0.31 against a limit of 0.24 for the ester, 1.59 against 0.61 for the Diels-Alder reaction). The claim is
therefore not made. The program does not count the choice "substituent only" in D, which the plan did not mention; including it
makes D worse. The full output is in `results/pathway/summary.txt`.
