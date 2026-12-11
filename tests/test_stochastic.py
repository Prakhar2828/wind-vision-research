"""Common-innovation parity and invariants for the optional Torch backend."""
from pathlib import Path
import runpy

import numpy as np
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None

from windvision.portable import PortableModel
from windvision.spectral import ensemble
from windvision.stochastic import TorchReconstructor


@unittest.skipIf(torch is None, "optional PyTorch dependency")
class StochasticTests(unittest.TestCase):
    def test_fp64(self):
        self.check_precision("float64", 2e-11)

    def test_fp32(self):
        root = Path(__file__).resolve().parents[1]
        bench = runpy.run_path(str(root / "benchmarks/benchmark_stochastic.py"))
        result = bench["run"]("cpu", 1, 2, 1, "float32", 1, 0)
        self.assertTrue(result["validation"]["passed"])

    def check_precision(self, precision, tolerance):
        root = Path(__file__).resolve().parents[1]
        model_dir = root / "model"
        if not model_dir.exists():
            model_dir = root / "release/windvision-internal-v3.1/model"
        if not model_dir.exists():
            self.skipTest("Optional portable model bundle excluded. Supply the approved bundle under model.")
        model = PortableModel.load(model_dir)
        predictor = model.predictor
        pairs = 3
        observed = np.random.default_rng(41).normal(12, 1, (2, len(predictor.observed), predictor.n_time))
        rng = np.random.default_rng(42)
        phase, dc, expected = [], [], []
        f, _, rank = model.interior.shape
        for field in observed:
            seed = int(rng.integers(1 << 31))
            innovations = np.random.default_rng(seed)
            phase.append(np.exp(1j * innovations.uniform(0, 2*np.pi, (f, pairs, rank))).transpose(1, 0, 2))
            dc.append(np.sqrt(2)*np.cos(innovations.uniform(0, 2*np.pi, (pairs, rank))))
            expected.append(ensemble(predictor, field, model.interior, model.dc, np.zeros(len(predictor.withheld)),
                                     np.random.default_rng(seed), pairs))
        backend = TorchReconstructor.from_portable(model, precision=precision)
        tracks = backend.observations(observed)
        mean = backend.mean(tracks)
        buffers = tuple(torch.from_numpy(np.stack(a)) for a in (phase, dc))
        pieces = list(backend.blocks(tracks, mean, pairs, pair_chunk=2, calibrated=False, innovations=buffers))
        actual = torch.cat([p[0] for p in pieces] + [p[1] for p in pieces], 1).numpy()
        np.testing.assert_allclose(actual, expected, rtol=0, atol=tolerance)
        np.testing.assert_array_equal(actual[:, :, predictor.observed],
                                      np.broadcast_to(observed[:, None], (2, 6, *observed.shape[1:])))
        np.testing.assert_allclose(actual.mean(1), mean, rtol=0, atol=2e-12)
        np.testing.assert_allclose(backend.spread()[predictor.withheld], model.sigma*model.multiplier,
                                   rtol=0, atol=tolerance)
        with self.assertRaisesRegex(ValueError, "finite real"):
            backend.observations(observed + 1j)
