# AIMNet2 repair test

On the GPU cluster, in a folder on $WORK (the software needs several GB):

    python3 -m zipfile -e repair.zip . && cd repair
    bash setup.sh          # once, on the login node, needs internet
    sbatch repair.job

180 tasks: 12 checkpoints x 3 held-out bridges x 5 training arms, 3 random seeds each.
One A40 is enough. If you request more GPUs with --gres=gpu:a40:N, train.py uses all of them.
If the job hits the time limit, submit it again: finished tasks are skipped.
Send back repair_results.tar.gz.
