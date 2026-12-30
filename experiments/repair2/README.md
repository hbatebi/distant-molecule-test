# AIMNet2 repair, round two

Put this folder next to the existing `repair` folder (it uses its software and weights):

    python3 -m zipfile -e repair2.zip . && cd repair2
    sbatch repair2.job

72 tasks, 3 seeds each. Submit again to continue after an interruption.
Send back repair2_results.tar.gz. Keep the models folder on the cluster.
