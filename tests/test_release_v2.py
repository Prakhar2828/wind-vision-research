import json
from pathlib import Path
import tempfile
import unittest

import numpy as np

from windvision.benchmark import benchmark, numpy_mean, partition, sharded_mean
from windvision.portable import PortableModel
from windvision.provenance import sha256

ROOT = Path(__file__).resolve().parents[1]
BUNDLE = ROOT / "model" if (ROOT / "model").exists() else ROOT / "release/windvision-internal-v1/model"


class ParallelTests(unittest.TestCase):
    def test_shards_preserve_field_order_and_values(self):
        x = np.random.default_rng(1).normal(size=(7, 3, 8))
        w = np.ones((5, 2, 3))
        self.assertEqual([s.stop - s.start for s in partition(7, 3)], [2, 2, 3])
        np.testing.assert_array_equal(sharded_mean(x, w, ["numpy"] * 3), numpy_mean(x, w))
        with self.assertRaises(ValueError):
            partition(2, 3)

    def test_small_benchmark(self):
        record = benchmark(["numpy"], [1, 2], 0, 2, "fp32")
        self.assertEqual(len(record["records"]), 2)
        self.assertLessEqual(record["records"][0]["max_error"], 1e-5)


@unittest.skipUnless(BUNDLE.exists(), "Optional portable model bundle excluded. Supply the approved bundle under model.")
class PortableTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = PortableModel.load(BUNDLE)
        with np.load(BUNDLE / "example_observations.npz", allow_pickle=False) as z:
            cls.args = {n: z[n] for n in z.files}

    def test_frozen_example(self):
        with np.load(BUNDLE / "example_reconstruction.npz", allow_pickle=False) as z:
            result = self.model.reconstruct(**self.args, seed=int(z["seed"]), pairs=len(z["samples"]) // 2)
            for k in ("mean", "sigma", "lower90", "upper90", "lower95", "upper95", "samples"):
                np.testing.assert_array_equal(result[k], z[k])

    def test_explicit_input_validation(self):
        for key, value in (("sensor_ids", self.args["sensor_ids"][::-1]),
                           ("coordinates", self.args["coordinates"] + 1),
                           ("times", self.args["times"][::-1]),
                           ("observed", np.full((40, 256), np.nan)),
                           ("seed", -1), ("pairs", True)):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.model.reconstruct(**(self.args | {key: value}))


class IntegrityTests(unittest.TestCase):
    def test_malformed_bundle_and_tamper(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            arrays = root / "spectral_model.npz"
            np.savez(arrays, observed=np.arange(40), withheld=np.arange(40, 100))
            manifest = root / "model_manifest.json"
            manifest.write_text(json.dumps({"schema_version": 1, "model_sha256": sha256(arrays)}))
            with self.assertRaisesRegex(ValueError, "array names or shapes"):
                PortableModel.load(root)
            arrays.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum"):
                PortableModel.load(root)


class ConfirmationTests(unittest.TestCase):
    def test_pooled_difference_bootstrap(self):
        from windvision.metrics import paired_pooled_rmse
        result = paired_pooled_rmse([4, 4, 4], [1, 1, 1], samples=20)
        self.assertTrue(result["point_gate_passed"])
        self.assertEqual(result["paired_95pct_ci_mps"], [1, 1])

    def test_protocol_rejects_sealed_source_and_overlap(self):
        from windvision.confirmation import validate_protocol
        from windvision.provenance import catalog
        ids = [str(i) for i in range(256)]
        spec = dict(schema_version=1, independence_evidence="mock only", role="confirmation",
                    field_ids=ids, development_field_ids=ids[:128],
                    observations_sha256="obs", truth_sha256="truth", reference_source_sha256="ref")
        with self.assertRaisesRegex(ValueError, "disjoint"):
            validate_protocol(spec)
        spec["development_field_ids"] = [f"d{i}" for i in range(128)]
        spec["reference_source_sha256"] = catalog()["sealed_exclusions"][0]["sha256"]
        with self.assertRaisesRegex(ValueError, "sealed"):
            validate_protocol(spec)
