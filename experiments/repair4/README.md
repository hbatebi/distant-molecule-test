Put this folder next to the folder `repair` on Alex. It uses the environment and weights in `repair`.

    python3 -m zipfile -e repair4.zip . && cd repair4
    sbatch repair4.job

The scan without training is done first and is the most important part.
If the time limit is reached, submit the same job again; finished tasks are skipped.
Send back `repair4_results.tar.gz` and keep the folder `models` on the cluster.
