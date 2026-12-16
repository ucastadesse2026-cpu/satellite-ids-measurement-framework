"""Unit checks for the packet-level protocol-aware Phase 1 baseline."""
import unittest

import numpy as np

from data.ccsds_parser import Window
from experiments.run_packet_protocol_aware import (ProtocolFeatureEncoder, detection_metrics,
                                                    raw_sequences)


def window(seqc, ts, apid=7, opcode=3):
    n = len(seqc)
    return Window(ptype=np.ones(n, dtype=np.int64), apid=np.full(n, apid),
                  seqc=np.asarray(seqc), ts=np.asarray(ts, dtype=float),
                  base_plen=np.arange(n) + 1, pad=np.zeros(n, dtype=np.int64),
                  opcode=np.full(n, opcode), sec=np.ones(n, dtype=bool), label=1,
                  attack_type="test")


class PacketProtocolAwareTest(unittest.TestCase):
    def test_causal_modulo_delta_and_interarrival_cross_sequences(self):
        x, y, _ = raw_sequences([window([16383, 0], [10, 11]), window([1, 2], [13, 14])])
        np.testing.assert_array_equal(x[:, :, 2].ravel(), [0, 1, 1, 1])
        np.testing.assert_array_equal(x[:, :, 5].ravel(), [0, 1, 2, 1])
        np.testing.assert_array_equal(y, [1, 1])

    def test_train_only_categories_and_unknown_test_identity(self):
        train = np.zeros((2, 1, 6)); train[:, 0, 0] = 1; train[:, 0, 1] = 5
        test = np.zeros((1, 1, 6)); test[0, 0, 0] = 2; test[0, 0, 1] = 9
        encoder = ProtocolFeatureEncoder().fit(train)
        encoded = encoder.transform(test)
        self.assertEqual(encoder.n_channels, 6)  # four numeric + one APID + one function
        self.assertEqual(encoded[..., 4:].sum(), 0.0)  # unknowns do not leak train categories
        self.assertEqual(encoder.unknown_rates(test), (1.0, 1.0))

    def test_metrics_include_auc_fpr_fnr(self):
        m = detection_metrics(np.array([0, 0, 1, 1]),
                              np.array([[0.9, 0.1], [0.1, 0.9], [0.2, 0.8], [0.8, 0.2]]))
        self.assertAlmostEqual(m["accuracy"], 0.5)
        self.assertAlmostEqual(m["balanced_accuracy"], 0.5)
        self.assertAlmostEqual(m["auc"], 0.5)
        self.assertAlmostEqual(m["fpr"], 0.5)
        self.assertAlmostEqual(m["fnr"], 0.5)


if __name__ == "__main__":
    unittest.main()
