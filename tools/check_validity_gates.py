#!/usr/bin/env python3
"""Audit the frozen V1--V4 validity gates on retained per-fit CSV results.

The script evaluates existing measurements only; it does not train models,
generate attacks, or create experimental results. By default it audits the
canonical CSVs shipped in results_final_5seed_v3/tables.
"""
from __future__ import annotations

import argparse
import csv
import math
from collections import Counter
from pathlib import Path
from typing import Dict, Iterable, List, Mapping, Tuple

Key = Tuple[str, str, str]  # seed, dataset, model


def v1_degenerate(fpr: float, fnr: float, threshold: float = 0.90) -> str:
    """Fail V1 when clean satellite FPR or FNR reaches the frozen threshold."""
    return "fail" if fpr >= threshold or fnr >= threshold else "pass"


def v2_nonadaptive(clean_acc: float, attacked_acc: float) -> str:
    """Flag V2 when attacked accuracy exceeds corresponding clean accuracy."""
    return "flag" if attacked_acc > clean_acc + 1e-12 else "pass"


def v3_support(n_windows: int, n_attack: int, minimum: int = 200) -> str:
    """Fail V3 unless both classes have the prespecified minimum support."""
    n_benign = n_windows - n_attack
    if n_benign < 0 or n_attack < 0 or n_attack > n_windows:
        raise ValueError("invalid attack/window counts")
    return "pass" if n_attack >= minimum and n_benign >= minimum else "fail"


def v4_feasibility(feasibility: float, threshold: float = 0.90) -> str:
    """Fail V4 when primary conformant-attack feasibility is below threshold."""
    return "pass" if feasibility >= threshold else "fail"


def _read_csv(path: Path) -> List[Dict[str, str]]:
    if not path.is_file():
        raise FileNotFoundError(f"required CSV not found: {path}")
    with path.open(newline="", encoding="utf-8-sig") as handle:
        return list(csv.DictReader(handle))


def _one(rows: Iterable[Mapping[str, str]], key: Key, label: str) -> Mapping[str, str]:
    matches = [row for row in rows if (row["seed"], row["dataset"], row["model"]) == key]
    if len(matches) != 1:
        raise ValueError(f"{label}: expected one row for {key}, found {len(matches)}")
    return matches[0]


def audit_results(results_dir: Path) -> List[Dict[str, object]]:
    """Return one primary-attack gate record per dataset/seed/model fit."""
    clean = [
        row for row in _read_csv(results_dir / "baseline_clean.csv")
        if row.get("domain") == "satellite"
    ]
    attacks = _read_csv(results_dir / "ccsds_attacks.csv")
    output: List[Dict[str, object]] = []

    for baseline in sorted(clean, key=lambda r: (r["model"], r["dataset"], int(r["seed"]))):
        key: Key = (baseline["seed"], baseline["dataset"], baseline["model"])
        primary = "transfer_ccsds" if baseline["model"] == "random_forest" else "pgd_ccsds"
        candidates = [
            row for row in attacks
            if (row["seed"], row["dataset"], row["model"]) == key
            and row["attack"] == primary
        ]
        if len(candidates) != 1:
            raise ValueError(f"primary attack: expected one row for {key}/{primary}, found {len(candidates)}")
        attack = candidates[0]
        clean_acc = float(baseline["acc"])
        n_windows = int(attack["n_windows"])
        n_attack = int(attack["n_attacked"])
        gates = {
            "V1": v1_degenerate(float(baseline["fpr"]), float(baseline["fnr"])),
            "V2": v2_nonadaptive(clean_acc, float(attack["acc"])),
            "V3": v3_support(n_windows, n_attack),
            "V4": v4_feasibility(float(attack["feasibility_rate"])),
        }
        if not all(math.isfinite(float(baseline[name])) for name in ("acc", "fpr", "fnr")):
            raise ValueError(f"non-finite clean metric for {key}")
        output.append({
            "seed": int(baseline["seed"]),
            "dataset": baseline["dataset"],
            "model": baseline["model"],
            "primary_attack": primary,
            "clean_acc": clean_acc,
            "attacked_acc": float(attack["acc"]),
            "clean_fpr": float(baseline["fpr"]),
            "clean_fnr": float(baseline["fnr"]),
            "n_windows": n_windows,
            "n_attack": n_attack,
            "n_benign": n_windows - n_attack,
            "feasibility": float(attack["feasibility_rate"]),
            **gates,
            "robustness_interpretable": all(status == "pass" for status in gates.values()),
            "terr_source": baseline.get("terr_source", "not_recorded"),
            "sat_source": baseline.get("sat_source", "not_recorded"),
        })
    return output


def write_records(records: List[Dict[str, object]], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(records[0]))
        writer.writeheader()
        writer.writerows(records)


def main() -> int:
    package_root = Path(__file__).resolve().parent.parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--results-dir", type=Path,
        default=package_root / "results_final_5seed_v3" / "tables",
        help="directory containing baseline_clean.csv and ccsds_attacks.csv",
    )
    parser.add_argument("--output", type=Path, help="optional per-fit audit CSV")
    args = parser.parse_args()
    records = audit_results(args.results_dir)
    if not records:
        raise ValueError("no satellite baseline fits found")
    if args.output:
        write_records(records, args.output)

    print(f"Audited {len(records)} existing per-fit primary-attack records; no new experiment was run.")
    for gate in ("V1", "V2", "V3", "V4"):
        counts = Counter(str(record[gate]) for record in records)
        print(f"{gate}: " + ", ".join(f"{status}={count}" for status, count in sorted(counts.items())))
    synthetic = sum(
        record["terr_source"] == "synthetic" or record["sat_source"] == "synthetic"
        for record in records
    )
    print(f"Synthetic-source records: {synthetic} (software checks only; never manuscript evidence)")
    print(f"Robustness-interpretable records: {sum(bool(r['robustness_interpretable']) for r in records)}")
    if args.output:
        print(f"Wrote per-fit audit: {args.output}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
