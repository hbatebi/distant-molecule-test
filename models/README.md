# Trained weights

The weights are attached to the release as `local_charge_weights.tar.gz` (about 300 MB) and are not stored in the
repository itself. Unpack the archive in the top folder, so that the files appear here:

    tar xzf local_charge_weights.tar.gz
    cd models && sha256sum -c SHA256SUMS

The archive holds 36 files named `<released model>__paired-4__seed<n>.pt`: the twelve AIMNet2 models, each trained three
times on DFT data with the local charge correction (4 angstrom). Each file contains only the trained parameters, in the
order used by `local_charge.py`; the released AIMNet2 model of the same name is loaded first.
