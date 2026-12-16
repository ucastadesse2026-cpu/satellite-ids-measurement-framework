# Data interfaces — no datasets included

This directory contains parsing, preprocessing, feature-schema, and sample-generation code only. No terrestrial datasets, satellite captures, labels, canonical result CSVs, converted streams, or generated samples are stored in the public repository.

## Author-provided data

All research datasets and canonical result files are supplied separately by the corresponding author. After receiving them:

1. Place terrestrial files under the appropriate local `data/raw/` subdirectory.
2. Place satellite packet streams, labels, mission documentation, and converted streams in local ignored paths specified in your run configuration.
3. Place canonical result CSVs in a local `results_final_5seed_v3/tables/` directory when table or validity-gate auditing is required.
4. Copy `configs/default.yaml` or `configs/new_capture.yaml` to a local configuration and update its paths and mission profile.
5. Confirm with `git status --ignored` that none of these files is staged for commit.

The expected satellite-stream interface is a packet stream plus per-packet labels. A label file contains `packet_index`, `label`, and `attack_type`; cFS-format streams also require capture-host `arrival_time` values. Adapt `data/ccsds_parser.py` and the mission profile to the author-provided documentation before analysis.

## Locally generated synthetic samples

`python data/make_samples.py` generates synthetic fixtures for software checks under `data/samples/`. These files are ignored by Git. Their invented traffic statistics have no scientific meaning and must never be described as NOS3 observations or manuscript evidence.

The `--real` option of `data/make_samples.py` is intended only for locally supplied author-provided datasets. Its outputs remain local and ignored.

## Analysis checklist

- Preserve chronological or session-aware splitting as appropriate for the supplied data.
- Fit encoders and scalers on training data only.
- Reset causal sequence and timing state at split boundaries.
- Validate packet candidates against the documented mission profile.
- Record software revisions, collection metadata, and per-fit outcomes.
- Keep exploratory diagnostics separate from confirmatory analysis.
