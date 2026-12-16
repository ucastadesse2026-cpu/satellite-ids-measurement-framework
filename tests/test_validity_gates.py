import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from tools.check_validity_gates import (
    audit_results,
    v1_degenerate,
    v2_nonadaptive,
    v3_support,
    v4_feasibility,
)


class TestValidityGates(unittest.TestCase):
    def test_frozen_thresholds(self):
        self.assertEqual(v1_degenerate(0.90, 0.0), "fail")
        self.assertEqual(v1_degenerate(0.0, 0.90), "fail")
        self.assertEqual(v1_degenerate(0.899, 0.899), "pass")
        self.assertEqual(v2_nonadaptive(0.5, 0.5001), "flag")
        self.assertEqual(v2_nonadaptive(0.5, 0.5), "pass")
        self.assertEqual(v3_support(400, 200), "pass")
        self.assertEqual(v3_support(399, 200), "fail")
        self.assertEqual(v4_feasibility(0.90), "pass")
        self.assertEqual(v4_feasibility(0.899), "fail")

    def test_canonical_per_fit_audit(self):
        root = Path(__file__).resolve().parent.parent
        records = audit_results(root / "results_final_5seed_v3" / "tables")
        self.assertEqual(len(records), 40)
        self.assertTrue(all(row["V1"] == "fail" for row in records))
        self.assertTrue(all(row["V3"] == "pass" for row in records))
        self.assertTrue(all(row["V4"] == "pass" for row in records))
        self.assertFalse(any(row["robustness_interpretable"] for row in records))
        self.assertFalse(any(
            row["terr_source"] == "synthetic" or row["sat_source"] == "synthetic"
            for row in records
        ))


if __name__ == "__main__":
    unittest.main()
