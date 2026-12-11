import copy
import unittest

from windvision.architecture import compare


def fixture(device, median):
    return dict(schema_version=2, hardware={"cuda:0":{"model":device}}, workload_sha256="x",
                seed=490925, iterations=12, warmup=4, environment=dict(
                    torch="same",cuda="same",numpy="same",tf32=False,torch_threads=1),
                records=[dict(device="cuda:0", device_name=device,precision="fp32", batch=64,
                              max_abs_bmm=1e-7,max_abs_loop=1e-7,tolerance=1e-5,
                              metrics={"device_resident":{"median_ms":median}})])


class ArchitectureTests(unittest.TestCase):
    def test_matched_fixture(self):
        result = compare(fixture("A", 2), fixture("B", 1))
        self.assertEqual(result["rows"][0]["right_speedup"]["device_resident"], 2)

    def test_reject_mismatch_and_failed_parity(self):
        a=fixture("A", 2)
        for mutation in (lambda b:b.update(workload_sha256="different"),
                         lambda b:b["environment"].update(torch="different"),
                         lambda b:b["records"][0].update(max_abs_bmm=float("nan")),
                         lambda b:b["records"][0].update(batch=32)):
            b=copy.deepcopy(a)
            mutation(b)
            with self.assertRaises(ValueError):
                compare(a,b)

    def test_sharding_protocol_cpu_fixture(self):
        from windvision.benchmark import scaling
        rows = scaling(["numpy", "numpy"], 4, 2, "fp32")
        self.assertEqual([(r["mode"],r["fields"]) for r in rows],
                         [("strong",4),("weak",4),("strong",4),("weak",8)])
        self.assertTrue(all(r["max_error"] <= 1e-5 for r in rows))
        self.assertAlmostEqual(rows[3]["throughput_gain"], 2*rows[3]["latency_speedup"])
