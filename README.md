# protocol_aware_ids_benchmark

Measurement and reproducibility code for *"Beyond Accuracy Under Attack: A Protocol-Conformant Validity Framework for Satellite Intrusion Detection"*. It implements standard and **CCSDS-conformant** packet-level attacks, the C1–C8 validator, the exact robustness-gap decomposition `G = G_domain + G_protocol`, operational V1–V4 identifiability gates, separability and feasibility diagnostics, defenses, a federated extension, and the derived packet-/short-sequence representation.

The code has been unit-tested: 41 validator, attack, metrics, and packet-feature tests pass. Neural and AutoAttack components additionally require `torch` and `adversarial-robustness-toolbox` (see `requirements.txt`).

**No datasets or experimental results are included.** All terrestrial datasets, NOS3/cFS streams, labels, mission profiles, and canonical result CSVs are provided separately by the corresponding author. Synthetic generators and `configs/smoke.yaml` are provided only for local pipeline testing; their outputs are not NOS3 observations and must not be cited as manuscript evidence.

## Setup

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt          # torch + ART are needed only for neural/AutoAttack parts
python -m unittest discover -s tests -v  # optional-dependency tests skip when unavailable
```

## Quick check (no PyTorch, no datasets): synthetic smoke run

```bash
python data/make_samples.py
python experiments/run_baseline.py       --config configs/smoke.yaml
python experiments/run_ccsds_attacks.py  --config configs/smoke.yaml
```

Generated samples, tables, figures, caches, and outputs remain local and are excluded by `.gitignore`. Never describe synthetic smoke output as real NOS3 results.

## Experiments with author-provided data

1. Obtain the datasets, mission documentation, and—only for table auditing—the canonical result CSVs from the corresponding author. See `data/README.md` for local interfaces.
2. Copy `configs/default.yaml` or `configs/new_capture.yaml` to a local configuration. Set the dataset paths, `data.satellite`, mission `profile`, and prespecified thresholds. Do not commit this configuration or any supplied data.
3. Run the required phases in order:

```bash
python experiments/run_baseline.py          --config configs/default.yaml
python experiments/run_standard_attacks.py  --config configs/default.yaml
python experiments/run_ccsds_attacks.py     --config configs/default.yaml
python experiments/run_defenses.py          --config configs/default.yaml
python experiments/run_federated.py         --config configs/default.yaml
python make_tables.py                       --config configs/default.yaml
```

For validity-gate auditing of author-provided canonical results:

```bash
python tools/check_validity_gates.py \
  --results-dir "<AUTHOR-PROVIDED-RESULTS-DIR>"
```

This audit reads existing measurements only; it does not run an experiment. All generated outputs and audit CSVs are ignored by Git.

## Layout

`attacks/` standard attacks, conformant attacks, C1–C8 validator · `data/` parsers, schemas, preprocessing, local synthetic generators · `models/` CNN, LSTM, Transformer, RF, and surrogates · `defenses/` AT and PAA · `evaluation/` metrics, gap, τ, onboard measures · `experiments/` phase entry points · `tools/` diagnostics, gate audit, and stream utilities · `tests/` · `configs/` · `make_tables.py`.

## Implementation notes

1. **Threat model:** only attack-class samples are perturbed; accuracy under attack is computed over the complete evaluated set. Benign windows remain unchanged.
2. **Conformant attacker:** only originating TC packets are editable. Changes are limited to padding length, inter-packet timing, and—for greedy-CCSDS—allocated APIDs. Replay is outside scope because it violates C3/C7.
3. **Feasibility:** a candidate introducing a new C1–C8 violation is rejected, the original window is retained, and the attack is counted as failed. Feasibility is reported separately from decision-level evasion success.
4. **Realizability:** feature-space validator rejection is a necessary-condition diagnostic and a lower bound on non-realizability, not a universal proof of physical unrealizability.
5. **pgd-ccsds** chains gradients through a finite-difference Jacobian of the feature map. **transfer-ccsds** optimizes against a differentiable surrogate and scores the resulting edits on the target.
6. **Identifiability:** V1–V4 are prespecified operational measurement gates, not population-identifiability theorems. A failed gate leaves numerical values inspectable but blocks robustness interpretation.
7. **Gap and transferability:** `G` uses the prespecified standard/conformant attack pair. τ is the defense-minus-baseline satellite gain divided by the corresponding terrestrial gain and is not applicable when its denominator condition fails.
8. **Feature necessity:** the 18-design validation-only diagnostic bounds separability over the evaluated window-aggregated schema family. It proves neither individual necessity of each omitted packet field nor sufficiency of the derived six-field replacement.
9. **Packet representation:** the derived fields are APID, function code, causal per-(packet type, APID) sequence-count delta modulo `2^14`, packet type, payload length, and causal inter-arrival time. Their sufficiency remains untested.
10. **Defenses:** PAA requires the paired clean-domain-exposure control. RF transfer/greedy evaluation is non-adaptive and must retain its V2 qualification.
11. **Federated extension:** FedAvg uses Dirichlet label-skewed shards; per-fit FPR/FNR are required before federated V1 can be assessed.
12. **Security:** attack generation is restricted to offline datasets and the authors' own simulator. The traffic generator requires private/loopback destinations and explicit `--i-own-this-simulator` acknowledgement. Never target real spacecraft, live links, or third-party systems.

## Reproducibility

Use seeds 1–5, chronological satellite splits, training-only encoders/scalers, causal state reset at split boundaries, fixed decision thresholds, and per-fit FPR/FNR logging. Preserve exploratory diagnostics separately from confirmatory analyses and do not select designs on the test split. All datasets, results, local configurations, caches, and generated outputs are excluded from Git.

Verify the public file manifest with:

```bash
sha256sum -c REPOSITORY_MANIFEST.sha256
```

