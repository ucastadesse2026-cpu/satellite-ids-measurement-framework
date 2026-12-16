"""Packet-/short-sequence protocol-aware in-domain baselines for the NOS3/cFS stream.

Example (real five-seed diagnostic)::

    OMP_NUM_THREADS=2 MKL_NUM_THREADS=2 python experiments/run_packet_protocol_aware.py \
        --config configs/nos3.yaml --seeds 1 2 3 4 5 --seq-lens 1 8 \
        --out-dir results_phase1_packet

The six measured fields are APID, function code, causal per-(type, APID) sequence-count
delta, packet type, payload length, and causal inter-arrival time. APID and function code
are one-hot encoded using TRAIN categories only. Continuous fields are transformed and
standardised using TRAIN statistics only. Sequences are non-overlapping and use the same
satellite_window_splits chronological 60/20/20 utility as the existing diagnostics. For
real captures, state is reset at each split boundary, so no delta or timing feature crosses
train/validation/test boundaries. Sequence labels use the manuscript's ``any`` rule.

Both requested classifiers are evaluated at a fixed 0.5 threshold. The test set is never
used for model or sequence-length selection. If several lengths are supplied, every result
is exploratory and must be reported without selecting a winner post hoc. Synthetic outputs
are explicitly marked as smoke tests and are not valid paper results.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

import numpy as np
import pandas as pd
import sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from config import load_config
from data.ccsds_parser import SEQ_MOD, Window
from data.preprocess import satellite_window_splits
from evaluation.metrics import classification_metrics
from models.torch_base import TorchIDS, nn

BASE_FIELDS = ("APID", "function_code", "sequence_count_delta", "packet_type",
               "payload_length", "inter_arrival_time")
METRICS = ("accuracy", "balanced_accuracy", "auc", "fpr", "fnr")


def raw_sequences(windows: Sequence[Window], continuous: bool = True) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """Return [sequence, time, six fields], labels, and attack types.

    For a real continuous stream, delta and inter-arrival state are causal within the supplied
    split. The first packet of a split has delta=0 and inter-arrival=0; later packets may use
    the preceding packet in an earlier sequence from the SAME split. Synthetic smoke windows
    are independent and use ``continuous=False`` to reset state at each window. No payload
    bytes are retained.
    """
    if not windows:
        raise ValueError("empty satellite split")
    length = len(windows[0])
    if length < 1 or any(len(w) != length for w in windows):
        raise ValueError("all windows must have the same nonzero length")
    x = np.zeros((len(windows), length, len(BASE_FIELDS)), dtype=np.float64)
    last_seq: Dict[Tuple[int, int], int] = {}
    last_time = None
    for i, w in enumerate(windows):
        if not continuous:
            last_seq, last_time = {}, None
        for j in range(length):
            ptype, apid = int(w.ptype[j]), int(w.apid[j])
            seqc, ts = int(w.seqc[j]), float(w.ts[j])
            if not np.isfinite(ts):
                raise ValueError(f"non-finite arrival time at sequence {i}, packet {j}")
            if last_time is not None and ts < last_time - 1e-9:
                raise ValueError("arrival times decrease within a satellite split")
            key = (ptype, apid)
            delta = (seqc - last_seq[key]) % SEQ_MOD if key in last_seq else 0
            inter_arrival = max(0.0, ts - last_time) if last_time is not None else 0.0
            x[i, j] = (apid, int(w.opcode[j]), delta, ptype,
                       max(0, int(w.plen[j])), inter_arrival)
            last_seq[key], last_time = seqc, ts
    y = np.asarray([int(w.label) for w in windows], dtype=np.int64)
    attack_types = [str(w.attack_type) for w in windows]
    return x, y, attack_types


class ProtocolFeatureEncoder:
    """Train-fitted encoding of the six protocol-aware fields."""

    def __init__(self):
        self.apids = np.array([], dtype=np.float64)
        self.functions = np.array([], dtype=np.float64)
        self.mean_ = None
        self.scale_ = None

    @staticmethod
    def _continuous(x: np.ndarray) -> np.ndarray:
        return np.stack((x[..., 2], np.log1p(x[..., 4]), np.log1p(x[..., 5])), axis=-1)

    def fit(self, x: np.ndarray) -> "ProtocolFeatureEncoder":
        self.apids = np.unique(x[..., 0])
        self.functions = np.unique(x[..., 1])
        cont = self._continuous(x).reshape(-1, 3)
        self.mean_ = cont.mean(axis=0)
        self.scale_ = cont.std(axis=0)
        self.scale_[self.scale_ < 1e-12] = 1.0
        return self

    @property
    def n_channels(self) -> int:
        return 4 + len(self.apids) + len(self.functions)

    def transform(self, x: np.ndarray) -> np.ndarray:
        if self.mean_ is None:
            raise RuntimeError("encoder must be fitted on training data first")
        n, length = x.shape[:2]
        out = np.zeros((n, length, self.n_channels), dtype=np.float32)
        out[..., 0] = x[..., 3]
        out[..., 1:4] = ((self._continuous(x) - self.mean_) / self.scale_).astype(np.float32)
        col = 4
        for values, field in ((self.apids, 0), (self.functions, 1)):
            for value in values:
                out[..., col] = (x[..., field] == value)
                col += 1
        if not np.isfinite(out).all():
            raise ValueError("non-finite encoded protocol feature")
        return out

    def unknown_rates(self, x: np.ndarray) -> Tuple[float, float]:
        unknown_apid = ~np.isin(x[..., 0], self.apids)
        unknown_function = ~np.isin(x[..., 1], self.functions)
        return float(unknown_apid.mean()), float(unknown_function.mean())


def detection_metrics(y: np.ndarray, probabilities: np.ndarray) -> Dict[str, float]:
    """Metrics at the preregistered fixed threshold; positive class is attack."""
    p = np.asarray(probabilities)[:, 1]
    pred = (p >= 0.5).astype(np.int64)
    base = classification_metrics(y, pred)
    auc = roc_auc_score(y, p) if len(np.unique(y)) == 2 else float("nan")
    return dict(accuracy=base["acc"], balanced_accuracy=balanced_accuracy_score(y, pred),
                auc=float(auc), fpr=base["fpr"], fnr=base["fnr"])


def build_cnn(n_channels: int, seed: int, epochs: int, patience: int,
              batch_size: int, lr: float) -> TorchIDS:
    """Lightweight 1-D CNN over the packet/time axis, not the feature axis."""
    class Net(nn.Module):
        def __init__(self, d_in: int):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv1d(d_in, 16, kernel_size=3, padding=1), nn.ReLU(),
                nn.Conv1d(16, 32, kernel_size=3, padding=1), nn.ReLU())
            self.pool = nn.AdaptiveAvgPool1d(1)
            self.head = nn.Sequential(nn.Dropout(0.1), nn.Linear(32, 2))

        def forward(self, x):
            z = self.conv(x.transpose(1, 2))
            return self.head(self.pool(z).squeeze(-1))

    return TorchIDS("packet_protocol_cnn", Net, n_channels, lr=lr, batch_size=batch_size,
                    epochs=epochs, patience=patience, class_weight="balanced", seed=seed)


def summarize(per_seed: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for (model, length), group in per_seed.groupby(["model", "seq_len"], sort=True):
        row = {"model": model, "seq_len": int(length), "n_seeds": int(len(group)),
               "sat_source": group.sat_source.iloc[0], "threshold": 0.5,
               "data_status": group.data_status.iloc[0]}
        for metric in METRICS:
            values = group[metric].astype(float)
            row[metric + "_mean"] = values.mean()
            row[metric + "_sd"] = values.std(ddof=1) if len(values) > 1 else 0.0
        rows.append(row)
    return pd.DataFrame(rows)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/nos3.yaml")
    ap.add_argument("--seeds", type=int, nargs="*", default=None)
    ap.add_argument("--seq-lens", type=int, nargs="+", default=[1, 8],
                    help="non-overlapping sequence lengths; 1 = packet level (default: 1 8)")
    ap.add_argument("--models", nargs="+", choices=("random_forest", "cnn_1d"),
                    default=["random_forest", "cnn_1d"])
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--epochs", type=int, default=20)
    ap.add_argument("--patience", type=int, default=4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--rf-jobs", type=int, default=2)
    args = ap.parse_args()
    if any(n < 1 for n in args.seq_lens) or len(set(args.seq_lens)) != len(args.seq_lens):
        ap.error("--seq-lens must contain unique positive integers")
    if args.epochs < 1 or args.patience < 1:
        ap.error("--epochs and --patience must be positive")

    cfg = load_config(args.config)
    seeds = args.seeds or cfg["seeds"]
    source = str(cfg["data"]["satellite"].get("source", "real"))
    status = "SYNTHETIC_SMOKE_TEST_NOT_FOR_PUBLICATION" if source == "synthetic" else "REAL_DATA_RESULTS"
    out_dir = args.out_dir or ("results_phase1_packet_synthetic" if source == "synthetic"
                               else "results_phase1_packet")
    table_dir = Path(ROOT) / out_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)
    per_seed_path = table_dir / "packet_protocol_aware_per_seed.csv"
    rows: List[Dict] = []
    started = datetime.now(timezone.utc).isoformat()

    for length in args.seq_lens:
        for seed in seeds:
            # This is the repository's existing split path. Real streams are chronological;
            # synthetic streams remain independent seed-generated smoke data by design.
            wtr, wva, wte = satellite_window_splits(cfg, seed, size=length, label_rule="any")
            raw_tr, ytr, _ = raw_sequences(wtr, continuous=source == "real")
            raw_va, yva, _ = raw_sequences(wva, continuous=source == "real")
            raw_te, yte, _ = raw_sequences(wte, continuous=source == "real")
            encoder = ProtocolFeatureEncoder().fit(raw_tr)
            xtr, xva, xte = map(encoder.transform, (raw_tr, raw_va, raw_te))
            unknown_apid, unknown_function = encoder.unknown_rates(raw_te)
            for model_name in args.models:
                t0 = time.perf_counter()
                if model_name == "random_forest":
                    rf_cfg = cfg.get("models", {}).get("random_forest", {})
                    model = RandomForestClassifier(
                        n_estimators=int(rf_cfg.get("n_estimators", 200)),
                        max_depth=rf_cfg.get("max_depth"), class_weight="balanced",
                        random_state=seed, n_jobs=args.rf_jobs)
                    model.fit(xtr.reshape(len(xtr), -1), ytr)
                    pva = model.predict_proba(xva.reshape(len(xva), -1))
                    pte = model.predict_proba(xte.reshape(len(xte), -1))
                else:
                    model = build_cnn(encoder.n_channels, seed, args.epochs, args.patience,
                                      args.batch_size, args.lr)
                    model.fit(xtr, ytr, xva, yva)
                    pva, pte = model.predict_proba(xva), model.predict_proba(xte)
                elapsed = time.perf_counter() - t0
                row = {"seed": int(seed), "sat_source": source, "data_status": status,
                       "seq_len": int(length), "label_rule": "any", "model": model_name,
                       "threshold": 0.5, "base_fields": "|".join(BASE_FIELDS),
                       "encoded_channels": encoder.n_channels,
                       "n_train": len(ytr), "n_val": len(yva), "n_test": len(yte),
                       "train_attack_share": float(ytr.mean()), "val_attack_share": float(yva.mean()),
                       "test_attack_share": float(yte.mean()),
                       "test_unknown_apid_rate": unknown_apid,
                       "test_unknown_function_rate": unknown_function,
                       "train_time_s": elapsed}
                row.update(detection_metrics(yte, pte))
                row.update({"val_" + k: v for k, v in detection_metrics(yva, pva).items()})
                rows.append(row)
                pd.DataFrame(rows).to_csv(per_seed_path, index=False)
                print(f"[packet] seed={seed} L={length} {model_name}: "
                      f"Acc={row['accuracy']:.4f} BA={row['balanced_accuracy']:.4f} "
                      f"AUC={row['auc']:.4f} FPR={row['fpr']:.4f} FNR={row['fnr']:.4f} "
                      f"[{status}]", flush=True)

    per_seed = pd.DataFrame(rows)
    summary = summarize(per_seed)
    summary.to_csv(table_dir / "packet_protocol_aware_summary.csv", index=False)
    config_bytes = Path(args.config).read_bytes()
    manifest = {
        "started_utc": started, "finished_utc": datetime.now(timezone.utc).isoformat(),
        "command": " ".join([sys.executable] + sys.argv), "config": args.config,
        "config_sha256": hashlib.sha256(config_bytes).hexdigest(),
        "seeds": seeds, "sequence_lengths": args.seq_lens, "models": args.models,
        "base_fields": BASE_FIELDS, "label_rule": "any", "threshold": 0.5,
        "split": "satellite_window_splits; real=chronological 60/20/20; non-overlapping sequences",
        "state_boundary": "sequence and arrival state reset at each split",
        "selection_rule": "fixed models and lengths; no test-based selection",
        "data_status": status,
        "environment": {"python": platform.python_version(), "numpy": np.__version__,
                        "pandas": pd.__version__, "scikit_learn": sklearn.__version__},
    }
    with open(Path(ROOT) / out_dir / "run_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=2)
    print(f"wrote {len(per_seed)} per-fit rows and {len(summary)} summaries -> {table_dir} [{status}]")
    if source == "synthetic":
        print("WARNING: SYNTHETIC SMOKE TEST ONLY; these numbers MUST NOT enter the manuscript.")


if __name__ == "__main__":
    main()
