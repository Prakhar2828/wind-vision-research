"""Regression test for the portable model FP32 failure and mixed arithmetic."""
import runpy
from pathlib import Path
import unittest

try:
    import torch
except ModuleNotFoundError as error:
    if error.name != "torch":
        raise
    torch = None


@unittest.skipIf(torch is None, "optional PyTorch dependency")
class MixedPrecisionTests(unittest.TestCase):
    def test_portable_gate(self):
        root = Path(__file__).resolve().parents[1]
        bundle = root / "model"
        if not bundle.exists():
            bundle = root / "release/windvision-final-internal-v4/model"
        if not bundle.exists():
            self.skipTest("Optional portable model bundle excluded. Supply the approved bundle under model.")
        diagnostic = runpy.run_path(str(root / "benchmarks/diagnose_portable_precision.py"))
        model = diagnostic["PortableModel"].load(bundle)
        previous = torch.get_num_threads()
        try:
            torch.set_num_threads(1)
            case = diagnostic["run"](model,41,42,2,1,1,False)
        finally:
            torch.set_num_threads(previous)
        self.assertTrue(case["variants"]["mean64"]["pass"])
        self.assertLess(case["variants"]["mean64"]["members"]["max_abs"],2e-5)
