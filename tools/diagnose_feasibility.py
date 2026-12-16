"""Standalone C1--C8 audit of attack-class satellite test windows.

    python tools/diagnose_feasibility.py --config configs/my_nos3.yaml \
        --seed 1 --dataset unsw_nb15

This entry point is model-independent and does not call the attack generator.
It parses each attack window directly through the protocol validator and
reports every violated constraint. ``--model`` is accepted only for backward
compatibility with earlier command lines and has no effect on the audit.
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from attacks.validator import validate_window
from experiments.common import load_bundles, profile_of
from config import load_config


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", required=True)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--model", help="ignored; retained for command-line compatibility")
    ap.add_argument("--dataset")
    a = ap.parse_args()
    cfg = load_config(a.config)
    ds = a.dataset or cfg["datasets"][0]
    _, sat = load_bundles(cfg, ds, a.seed)
    prof = profile_of(cfg)
    windows = [w for w in sat["w_test"] if w.label == 1]
    codes, examples = Counter(), {}
    nonconformant = 0
    for index, window in enumerate(windows):
        # Passing the window as its own reference also checks C8 invariants
        # without invoking or reconstructing an adversarial candidate.
        violations = validate_window(window, prof, original=window)
        if violations:
            nonconformant += 1
        for violation in violations:
            code = violation.code
            codes[code] += 1
            examples.setdefault(code, f"window {index}: {violation.message}")
    conformant = len(windows) - nonconformant
    print(f"attack windows: {len(windows)}; conformant: {conformant}; nonconformant: {nonconformant}")
    for code, count in sorted(codes.items()):
        print(f"  {code}: {count} violations, e.g. {examples[code]}")
    if not codes:
        print("  no violations recorded (every attack window satisfies C1--C8).")
    return 1 if nonconformant else 0


if __name__ == "__main__":
    sys.exit(main())
