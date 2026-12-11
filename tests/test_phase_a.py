"""Small deterministic numerical fixtures. No historical archive access."""
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from windvision.provenance import catalog, save_new, sha256, verify
from windvision.replay import read_partition
from windvision.spectral import SpectralPredictor, ensemble, marginal_sigma


class SpectralTests(unittest.TestCase):
    def setUp(self):
        self.rng = np.random.default_rng(198)
        self.model = SpectralPredictor(np.array([1]), np.array([0]), np.array([23., 11.]),
                                       np.zeros((5, 1)), np.zeros((5, 1)), np.ones((5, 1, 1)), 8)
        self.obs = self.rng.normal(size=(1, 1, 8))

    def test_profile_fft_roundtrip(self):
        np.testing.assert_allclose(self.model.predict(self.obs), self.obs + 12., atol=1e-12)

    def test_complex_phase_transfer(self):
        self.model.transfer = self.model.transfer.astype(complex)
        self.model.transfer[1] = 1j
        t = np.arange(8) * np.pi / 4
        observed = (11 + np.cos(t))[None, None]
        np.testing.assert_allclose(self.model.predict(observed)[0, 0], 23 - np.sin(t))

    def test_fft_normalization(self):
        self.model.transfer[:] = 0
        self.model.mean_missing[0, 0] = np.sqrt(8) / 49
        np.testing.assert_allclose(self.model.predict(self.obs), 24.)

    def test_withheld_truth_mutation(self):
        field = self.rng.normal(size=(1, 2, 8))
        pred = self.model.predict(field[:, self.model.observed])
        field[:, self.model.withheld] = 1e10
        np.testing.assert_array_equal(pred, self.model.predict(field[:, self.model.observed]))

    def test_reject_full_field_and_bad_mask(self):
        with self.assertRaises(ValueError):
            self.model.predict(np.ones((1, 2, 8)))
        self.model.observed[:] = 0
        with self.assertRaises(ValueError):
            self.model.__post_init__()

    def test_factor_variance_and_nyquist(self):
        fac = np.zeros((5, 2, 2), complex)
        fac[1:4, 0, 0] = 1j
        fac[-1] = 900
        interior, dc = self.model.effective_factors(fac, np.diag([2., 0.]))
        np.testing.assert_allclose(marginal_sigma(interior, dc, 8), np.sqrt(10/8))

    def test_ensemble_exact_observations_and_replay(self):
        fac = self.rng.normal(size=(5, 2, 2))
        interior, dc = self.model.effective_factors(fac, np.eye(2))
        def draw():
            return ensemble(self.model, self.obs[0], interior, dc, np.zeros(1),
                            np.random.default_rng(4))
        out = draw()
        np.testing.assert_array_equal(out, draw())
        np.testing.assert_array_equal(out[:, 1], np.broadcast_to(self.obs[0, 0], (16, 8)))
        np.testing.assert_allclose(out[:, 0].mean(axis=0), self.model.predict(self.obs)[0, 0])

    def test_split_rejected_before_data_read(self):
        with self.assertRaisesRegex(ValueError, "development split"):
            read_partition("absent-file", [1], [1], [0], [1], [])


class ProvenanceTests(unittest.TestCase):
    def test_catalog(self):
        m = catalog()
        self.assertEqual(len(m["inputs"]), 14)
        hashes = {v["expected_sha256"] for v in m["inputs"].values()}
        self.assertTrue(all(len(h) == 64 for h in hashes))
        self.assertTrue(hashes.isdisjoint(s["sha256"] for s in m["sealed_exclusions"]))
        parent = np.array(m["inputs"]["wind512"]["parent_id_map"])
        train = parent[m["split"]["training_local_ids"]]
        dev = parent[m["split"]["development_local_ids"]]
        self.assertEqual((len(train), len(dev)), (448, 64))
        self.assertFalse(set(train) & set(dev))

    def test_append_only_json(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "result.json"
            save_new(p, {"ok": True})
            with self.assertRaises(FileExistsError):
                save_new(p, {"ok": False})
            self.assertEqual(json.loads(p.read_bytes()), {"ok": True})

    def test_digest_verification_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fixture"
            p.write_bytes(b"model")
            record = {"source_path": "fixture", "expected_sha256": sha256(p)}
            with patch("windvision.provenance.catalog", return_value={"inputs": {"model": record}}):
                self.assertEqual(verify(tmp, ["model"])["model"]["bytes"], 5)
                p.write_bytes(b"changed")
                with self.assertRaisesRegex(ValueError, "SHA-256"):
                    verify(tmp, ["model"])


if __name__ == "__main__":
    unittest.main()
