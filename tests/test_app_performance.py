import io
import json
import unittest
from pathlib import Path

import numpy as np

from windvision.app import diagnostics, load_observations, predict
from windvision.performance import crossover
from windvision.portable import PortableModel

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "model" if (ROOT / "model").exists() else ROOT / "release/windvision-internal-v1/model"


class LocalInferenceTests(unittest.TestCase):
    @unittest.skipUnless(BUNDLE.exists(), "Optional portable model bundle excluded. Supply the approved bundle under model.")
    def test_observation_payload_and_result(self):
        raw = (BUNDLE / "example_observations.npz").read_bytes()
        fixture = load_observations(raw)
        for payload in (raw, json.dumps({k: v.tolist() for k,v in fixture.items()}).encode()):
            result = predict(PortableModel.load(BUNDLE), payload, 42, 2)
            np.testing.assert_array_equal(result["mean"][fixture["sensor_ids"]], fixture["observed"])
            self.assertEqual(result["psd"].shape, (100, 129))
            self.assertEqual(result["acf"].shape, (100, 65))
            self.assertEqual(result["samples"].shape, (4, 100, 256))
            np.testing.assert_allclose(result["correlation"], result["correlation"].T, atol=1e-12)

    def test_bad_payloads(self):
        bad_archive = io.BytesIO()
        np.savez_compressed(bad_archive, observed=np.zeros(400_000))
        for raw in (bad_archive.getvalue(), b"[]", b" " * 2_000_001):
            with self.assertRaises(ValueError):
                load_observations(raw)

    def test_known_diagnostics(self):
        t = np.arange(256) / 4
        x = np.sin(2 * np.pi * t)
        result = diagnostics(np.stack([x, -x, np.zeros_like(x)]), t)
        self.assertEqual(result["frequency_hz"][np.argmax(result["psd"][0])], 1.)
        np.testing.assert_allclose(result["correlation"][:2, :2], [[1, -1], [-1, 1]])
        self.assertAlmostEqual(result["acf"][0,0], 1.)
        np.testing.assert_array_equal(result["acf"][2], np.zeros(65))

    def test_crossover(self):
        sample = [{"batch": 2, "backend": "cpu", "resident": {"median_ms": 4}},
                  {"batch": 2, "backend": "cuda:0", "resident": {"median_ms": 1},
                   "end_to_end": {"median_ms": 2}, "peak_allocated_bytes": 200,
                   "incremental_peak_bytes": 120}]
        row = crossover(sample)[0]
        self.assertEqual(row["end_to_end_speedup"], 2)
        self.assertEqual(row["resident_fields_s"], 2000)


class CoreValidationTests(unittest.TestCase):
    @unittest.skipUnless(BUNDLE.exists(), "Optional portable model bundle excluded. Supply the approved bundle under model.")
    def test_malformed_bundle_cases(self):
        import tempfile
        from windvision.provenance import sha256
        with np.load(BUNDLE / "spectral_model.npz", allow_pickle=False) as source:
            valid = {k: source[k] for k in source.files}
        cases = [
            ("schema", {}, 55),
            ("malformed numeric type", {"xyz": valid["xyz"].astype(str)}, 1),
            ("nonfinite", {"xyz": np.full((100, 3), np.nan)}, 1),
            ("noninteger", {"observed": valid["observed"].astype(float)}, 1),
            ("duplicated sensor", {"observed": np.repeat(valid["observed"][0], 40)}, 1),
            ("complex geometry", {"xyz": valid["xyz"].astype(complex)}, 1),
            ("invalid time", {"times": valid["times"][::-1]}, 1),
            ("invalid count", {"n_time": np.array(200)}, 1),
            ("invalid sigma", {"sigma": np.zeros(60)}, 1),
            ("inconsistent sigma", {"sigma": valid["sigma"] * 2}, 1),
            ("nonpositive multiplier", {"multiplier": np.array(0.)}, 1),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            path = root / "spectral_model.npz"
            for label, changes, version in cases:
                with self.subTest(label=label):
                    np.savez(path, **(valid | changes))
                    (root / "model_manifest.json").write_text(json.dumps(
                        {"schema_version": version, "model_sha256": sha256(path)}))
                    with self.assertRaises(ValueError):
                        PortableModel.load(root)

    @unittest.skipUnless(BUNDLE.exists(), "Optional portable model bundle excluded. Supply the approved bundle under model.")
    def test_invalid_tracks_and_spectral_patterns(self):
        from dataclasses import replace
        from windvision.spectral import ensemble, marginal_sigma
        portable = PortableModel.load(BUNDLE)
        model = portable.predictor
        with self.assertRaises(ValueError):
            replace(model, n_time=255)
        with self.assertRaises(ValueError):
            replace(model, profile=model.profile*np.nan)
        with self.assertRaises(ValueError):
            replace(model, transfer=model.transfer[:1])
        with self.assertRaises(ValueError):
            model.predict(np.full((1,40,256), np.nan))
        with self.assertRaises(ValueError):
            model.effective_factors(np.empty((4,100,100)), np.eye(100))
        with self.assertRaises(ValueError):
            marginal_sigma(np.zeros((127,60,1)), np.zeros((60,1)), 256)
        with self.assertRaises(ValueError):
            ensemble(model, np.zeros((40,256)), None, None, None, None, pairs=0)
        fixture = load_observations((BUNDLE / "example_observations.npz").read_bytes())
        for tracks in (np.zeros((40,256), complex), np.zeros((40,255))):
            with self.assertRaises(ValueError):
                portable.reconstruct(**(fixture | {"observed": tracks}))
        np.testing.assert_array_equal(model.predict(fixture["observed"][None])[0],
                                      model.predict(np.repeat(fixture["observed"][None],3,axis=0))[2])

    def test_metrics_reject_invalid_data(self):
        from windvision.metrics import probabilistic_scores, paired_improvement, paired_pooled_rmse
        x = np.zeros((3,2,5))
        for case in (lambda: probabilistic_scores(x, x, 0),
                     lambda: probabilistic_scores(x, x[0], 1),
                     lambda: probabilistic_scores(x, x*np.nan, 1),
                     lambda: paired_improvement([], []),
                     lambda: paired_improvement([1, np.nan], [1, 3]),
                     lambda: paired_improvement([1], [1, 3]),
                     lambda: paired_pooled_rmse([1], [1]),
                     lambda: paired_pooled_rmse([1, -1], [1, 1]),
                     lambda: paired_pooled_rmse([0,0], [1,1])):
            with self.assertRaises(ValueError):
                case()
