import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

from hardware.baselines.common import ROOT, read
from hardware.baselines.component_compare import BASELINES
from hardware.baselines.components.common import COMPONENT_CONFIGS, model_inputs, workload_profile
from hardware.component_timing import run_graph
from hardware.dataflow import build, read_workloads
from hardware.harp_ablation import run
from hardware.harp_workload import compile_workload, load_profiles


class FixedComponentReplayTest(unittest.TestCase):
    def test_replays_profile_update_without_reference_tables(self):
        archive = ROOT.parent / "results/component-profile-update/evaluation.json"
        expected = json.loads(archive.read_text())
        with tempfile.TemporaryDirectory() as directory:
            work = Path(directory)
            shutil.copytree(ROOT, work / "hardware",
                            ignore=shutil.ignore_patterns("reference", "results", "tests", "__pycache__"))
            result = subprocess.run(
                [sys.executable, "-E", "-B", "-m", "hardware.component_study",
                 "--fixed", "--out", "evaluation.json"],
                cwd=work, capture_output=True, text=True,
            )
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertEqual(json.loads((work / "evaluation.json").read_text()), expected)


    def test_report_cycles_come_directly_from_calibrated_component_scheduling(self):
        name = "dit-xl2-512"
        specs = read_workloads(ROOT / "workloads/dataflow")
        graph = build(specs[name])
        profiles, _ = load_profiles(ROOT / "workloads/harp/component-profile-update", set(specs))
        report = read(ROOT.parent / "results/component-profile-update/evaluation.json")
        for method in ("harp", *BASELINES):
            with self.subTest(method=method):
                timing = read(COMPONENT_CONFIGS / f"{method}.json")
                self.assertNotIn("cycle_scale", timing)
                if method == "harp":
                    resources = read(ROOT / "configs/harp.json")["hardware"]
                else:
                    profile, _, resources, _ = model_inputs(method, normalized=True)
                self.assertEqual(set(timing["service_rates"]), set(resources["rates"]))
                resources = {**resources, "rates": timing["service_rates"]}
                if method == "harp":
                    work = compile_workload(graph, profiles[name], "combined")
                    backend = read(ROOT / "configs/harp-ablation.json")["backends"]["harp"]
                    outcome = run(graph, work, resources, backend)
                else:
                    phases = BASELINES[method].phases(graph, workload_profile(profile, name))
                    outcome = run_graph(graph, resources, phases)
                actual = report["fixed_parameter_timing"]["methods"][method]["workloads"][name]
                self.assertEqual(actual["effective_cycles"], outcome["cycles"])
                self.assertEqual(actual["latency_ms"], outcome["seconds"] * 1000)
