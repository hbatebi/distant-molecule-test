# Distant-molecule test for other model families

Put this folder anywhere on Alex, for example next to `repair4`. It needs about 40 GB.

    python3 -m zipfile -e families.zip . && cd families
    bash setup.sh          # login node, once: three environments and the weights
    sbatch screen.job

Send back `families_results.tar.gz`. If the time limit is reached, submit again; finished models are skipped.
The job continues when a model is missing or fails, so nothing has to be complete before you submit.

## UMA and eSEN (optional)
Their weights need your own approved access on Hugging Face: https://huggingface.co/facebook/UMA and
https://huggingface.co/facebook/OMol25. After approval, on the login node inside this folder:

    HF_HOME=$PWD/hf envB/bin/hf auth login      # paste the read token here, never into a chat
    bash setup.sh && sbatch screen.job

## Analysis plan, written on 30 December 2026 before any new family was run
1. Quantity: change of the NO2 minus NMe2 barrier difference caused by the substituent standing on a separate
   benzene 100 A away. True value zero.
2. Main test: over model families, this value correlates with the mean signed error of the remote bridges,
   separately for the ester (10 bridges) and the Diels-Alder reaction (7 bridges). Expected sign: positive.
3. Second test: models with a value above +0.5 for the ester give the wrong direction for most ester bridges,
   models below do not. The limit 0.5 was read from the 12 AIMNet2 models and is now fixed.
4. Expected zero by construction: MACE-OFF23, MACE-OMOL, DPA4 (no charge balancing between neutral molecules).
5. Not expected: that models without the effect are accurate. They can still give effects that are too weak.
6. Known exception: for the hydration energies the 12 AIMNet2 models show no correlation (r = 0.19).
