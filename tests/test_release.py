import json
from pathlib import Path
import unittest
from unittest.mock import patch
from tensorlab.preflight import check, probe
from tensorlab.suite import normalize_suite, fingerprint


class ReleaseTests(unittest.TestCase):
    def test_gpu_suite_real_cuda_only(self):
        path = Path(__file__).resolve().parents[1] / "suites" / "gpu-regression.json"
        suite = normalize_suite(json.loads(path.read_text()))
        self.assertEqual(len(suite["cases"]), 3)
        self.assertTrue(all(c["parameters"]["device"] == "cuda" for c in suite["cases"]))
        self.assertEqual({c["parameters"]["precision"] for c in suite["cases"] if c["kind"] == "benchmark"},
                         {"fp32", "amp-fp16"})
        self.assertEqual(next(c for c in suite["cases"] if c["kind"] == "inference")["parameters"]["backend"], "torch")

    @patch("tensorlab.preflight.inspect_hardware", return_value={"torch": {"installed": False}})
    @patch("tensorlab.preflight.probe", return_value={"status": "blocked"})
    def test_gpu_not_available_not_ready(self, _probe, _hardware):
        self.assertEqual(check()["cuda_workload"], "blocked")

    @patch("tensorlab.preflight.shutil.which", return_value=None)
    def test_unavailable_command(self, _which):
        self.assertEqual(probe(["missing"])["status"], "unavailable")

    @patch("tensorlab.suite.inspect_hardware", return_value={"os":"test","python":"3.12","cpu":"x",
           "logical_cpus":4,"ram_bytes":1000,"torch":{},"gpus":[],"gpu_driver_versions":["123"]})
    def test_driver_in_fingerprint(self, _hardware):
        self.assertEqual(fingerprint("machine")["gpu_driver_versions"], ["123"])
