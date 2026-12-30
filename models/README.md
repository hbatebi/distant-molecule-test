# Trained weights

Files are named `<released model>__<version>__seed<n>.pt`. Each file holds the trained parameters in the order used by
`local_charge.py`; the released AIMNet2 model of the same name is loaded first.

- `repair4/*__paired-4__*`: DFT data and local correction (4 Å), the version recommended here
- `repair3/`: DFT data and distance condition, or distance condition only
- `repair2/`: DFT data only
