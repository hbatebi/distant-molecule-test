Put this folder next to the folders `repair` and `repair2` on Alex. It uses the environment and weights in `repair`.

    python3 -m zipfile -e repair3.zip . && cd repair3
    sbatch repair3.job

If the time limit is reached, submit the same job again; finished tasks are skipped.
For more GPUs change `--gres=gpu:a40:1` to `--gres=gpu:a40:4` and `--ntasks=16` to `--ntasks=64`.
Send back `repair3_results.tar.gz` and keep the folder `models` on the cluster.
