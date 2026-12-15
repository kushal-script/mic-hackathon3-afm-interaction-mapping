# Chemical interaction mapping of surfaces with AFM

Machine Learning for Microscopy Hackathon 3, challenge 3.5.

Goal: reconstruct the quantitative tip-sample potential energy surface (PES) of cobalt phthalocyanine (CoPc) on Au(111) from the TipVoxel simulator, in as little simulated acquisition time as possible, with an error bar on every value, and separate the apex contribution from the rest of the tip.

## External inputs

- Simulator: [TipVoxel](https://github.com/yunusedogan/TipVoxel) v1.1.0, cloned into `vendor/TipVoxel/`.
- Data: the CoPc current and frequency-shift volume from [Zenodo 25105350](https://doi.org/10.5281/zenodo.25105350), saved as `data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5`.

Neither is stored in this repository.

## Setup

```bash
git clone https://github.com/yunusedogan/TipVoxel vendor/TipVoxel
git -C vendor/TipVoxel checkout v1.1.0
python3.11 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

Scripts live in `ps35/` and are run from the repository root, for example `.venv/bin/python -I ps35/audit_dataset.py data/zenodo_25105350/CoPc_Current_FrequencyShift_clean.h5`.
