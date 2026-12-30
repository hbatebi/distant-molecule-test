Put this folder next to `repair`, `repair2`, `repair3` (and `repair4` if it is finished) on Alex.

    python3 -m zipfile -e transfer.zip . && cd transfer
    sbatch transfer.job

It only evaluates existing models. Models added later are picked up when the job is submitted again.
Send back `transfer_results.tar.gz`.
