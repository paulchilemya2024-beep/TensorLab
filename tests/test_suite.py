import copy
import json
from pathlib import Path
import tempfile
import unittest
from tensorlab.suite import normalize_suite,canonical_hash,quality,compare_reports,run_suite

def spec():
    return {"name":"test","repeats":2,"timeout_s":30,"cases":[
        {"name":"mock","kind":"inference","parameters":{"device":"cpu","backend":"mock","requests":12,"warmup":0},
         "metrics":{"completed_rps":{"max_regression_pct":10,"absolute_tolerance":2,"min":1},
                    "failure_pct":{"max_regression_pct":0,"max":0}}}]}

def report(throughput=100,failures=0):
    config=normalize_suite(spec())
    env={"machine_tag":"test"}
    return {"schema_version":1,"status":"passed","spec":config,"spec_sha256":canonical_hash(config),
            "environment":env,"environment_sha256":canonical_hash(env),
            "aggregates":[{"case":"mock","metric":"completed_rps","direction":"higher","valid_trials":2,"median":throughput},
                          {"case":"mock","metric":"failure_pct","direction":"lower","valid_trials":2,"median":failures}]}

class SuiteTests(unittest.TestCase):
    def test_policy_and_validation(self):
        s=normalize_suite(spec())
        self.assertEqual(s["cases"][0]["parameters"]["device"],"cpu")
        self.assertTrue(quality(s["cases"][0],{"completed_rps":None,"failure_pct":1}))
        self.assertEqual(quality(s["cases"][0],{"completed_rps":100,"failure_pct":0}),[])
        bad=spec();bad["cases"][0]["parameters"]["output"]="bad"
        with self.assertRaises(ValueError): normalize_suite(bad)
        bad=spec();bad["cases"][0]["parameters"]["device"]="auto"
        with self.assertRaises(ValueError): normalize_suite(bad)

    def test_regression_directions_and_zero(self):
        self.assertEqual(compare_reports(report(),report(95))["status"],"passed")
        self.assertEqual(compare_reports(report(),report(89))["status"],"regression")
        self.assertEqual(compare_reports(report(),report(100,1))["status"],"regression")
        self.assertEqual(compare_reports(report(),report(92))["aggregates"][0]["regression_pct"],8)

    def test_incomparable(self):
        a,b=report(),report()
        b["environment"]={"machine_tag":"other"}
        b["environment_sha256"]=canonical_hash(b["environment"])
        self.assertEqual(compare_reports(a,b)["status"],"inconclusive")
        b=report();b["aggregates"][0]["valid_trials"]=1
        self.assertEqual(compare_reports(a,b)["status"],"inconclusive")
        b=report();b["aggregates"].append(copy.deepcopy(b["aggregates"][0]))
        self.assertEqual(compare_reports(a,b)["status"],"inconclusive")
        b=report();b["status"]="failed"
        self.assertEqual(compare_reports(a,b)["status"],"inconclusive")

    def test_actual_suite(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder=Path(tmp)/"run"
            data=run_suite(spec(),folder,"unit-test")
            self.assertEqual(data["status"],"passed")
            self.assertEqual(len(data["trials"]),2)
            self.assertEqual(data["aggregates"][0]["valid_trials"],2)
            self.assertTrue((folder/"suite.csv").is_file())
            self.assertEqual(json.loads((folder/"suite.json").read_text()),data)
            self.assertEqual(compare_reports(data,data)["status"],"passed")
            with self.assertRaises(FileExistsError): run_suite(spec(),folder)

