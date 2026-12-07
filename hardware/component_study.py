"""Run component timing sensitivities with configured work and resource rates."""

import argparse
from pathlib import Path
from statistics import geometric_mean

from .baselines.common import PERFORMANCE_INPUTS, ROOT, digest, read, write
from .baselines.component_compare import BASELINES
from .baselines.components.common import COMPONENT_CONFIGS, calibrated_resources, model_inputs, workload_profile
from .component_timing import run_graph
from .dataflow import build, read_workloads
from .harp_ablation import run
from .harp_workload import compile_workload, fingerprint, load_profiles
from .matched_npu_ablation import reconstruct as matched_npu_timing


def timing_metrics(outcome, config, h100_ms):
    """Report the schedule and two resource lower bounds on its latency."""
    clock_hz = config["clock_hz"]
    resource_ms = {engine: cycles / clock_hz * 1000
                   for engine, cycles in outcome["resource_cycles"].items()}
    # This bound allows arbitrary overlap within each layer but preserves layer order.
    layer_cycles = sum(max(row["resource_cycles"].values(), default=0) * row["repetitions"]
                       for row in outcome["layers"])
    trajectory_cycles = max(outcome["resource_cycles"].values(), default=0)
    if not 0 < trajectory_cycles <= layer_cycles <= outcome["cycles"]:
        raise ValueError("Resource lower bounds do not agree with the schedule")
    scheduled_ms = outcome["seconds"] * 1000
    return {
        "cycles": outcome["cycles"],
        "scheduled_ms": scheduled_ms,
        "layer_overlap_bound_ms": layer_cycles / clock_hz * 1000,
        "trajectory_overlap_bound_ms": trajectory_cycles / clock_hz * 1000,
        "hbm_bytes": outcome["hbm_bytes"],
        "resource_busy_ms": resource_ms,
        "bottleneck_resource": max(resource_ms, key=resource_ms.get),
        "speedup_vs_configured_h100": h100_ms / scheduled_ms,
        "speedup_ceiling_vs_configured_h100": h100_ms / (trajectory_cycles / clock_hz * 1000),
    }


def at_pe_rate(config, pe_rate):
    return {**config, "rates": {**config["rates"], "pe": pe_rate}}


def aggregate(rows):
    return {
        "workloads": rows,
        "geomean_speedup_vs_configured_h100": geometric_mean(
            row["speedup_vs_configured_h100"] for row in rows.values()),
        "geomean_speedup_ceiling_vs_configured_h100": geometric_mean(
            row["speedup_ceiling_vs_configured_h100"] for row in rows.values()),
    }


def fixed_parameter_timing(graphs, profiles, inputs, hardware, backend):
    results = {}
    for method in ("harp", *BASELINES):
        if method == "harp":
            config = calibrated_resources(method, hardware)
        else:
            profile, _, architecture, _ = model_inputs(method, normalized=True)
            config = calibrated_resources(method, architecture)
        estimates = {}
        for name, graph in graphs.items():
            if method == "harp":
                tasks = compile_workload(graph, profiles[name], "combined")
                outcome = run(graph, tasks, config, backend)
            else:
                phases = BASELINES[method].phases(graph, workload_profile(profile, name))
                outcome = run_graph(graph, config, phases)
            latency_ms = outcome["seconds"] * 1000
            estimates[name] = {
                "effective_cycles": outcome["cycles"],
                "latency_ms": latency_ms,
                "speedup_vs_configured_h100": inputs[name]["h100_reference_ms"] / latency_ms,
            }
        results[method] = {
            "workloads": estimates,
            "geomean_speedup_vs_configured_h100": geometric_mean(
                row["speedup_vs_configured_h100"] for row in estimates.values()),
        }
    harp_ms = {name: row["latency_ms"] for name, row in results["harp"]["workloads"].items()}
    matched = matched_npu_timing(read(ROOT / "workloads/harp/matched-npu.json"), harp_ms)
    hashes = {method: digest(COMPONENT_CONFIGS / f"{method}.json") for method in results}
    return {"parameters_sha256": fingerprint(hashes), "methods": results,
            "matched_npu": matched}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fixed", action="store_true",
                        help="Replay the six updated profiles with calibrated component service rates")
    args = parser.parse_args()
    inputs = read(PERFORMANCE_INPUTS)["workloads"]
    specs = read_workloads(ROOT / "workloads/dataflow")
    graphs = {name: build(spec) for name, spec in specs.items()}
    profile_dir = "component-profile-update" if args.fixed else "revised"
    profiles, profile_sha256 = load_profiles(ROOT / "workloads/harp" / profile_dir, set(specs))
    hardware_path = ROOT / "configs/harp.json"
    backends_path = ROOT / "configs/harp-ablation.json"
    legacy_path = ROOT / "workloads/harp/matched-npu.json"
    hardware = read(hardware_path)["hardware"]
    backends = read(backends_path)["backends"]
    if args.fixed:
        fixed = fixed_parameter_timing(graphs, profiles, inputs, hardware, backends["harp"])
        write(args.out, {"schema_version": 2, "model": "fixed_component_timing",
                         "algorithm_profiles_sha256": profile_sha256,
                         "fixed_parameter_timing": fixed})
        return
    current_issue = backends["harp"]["sparse_issue_utilization"]
    current_pe = hardware["rates"]["pe"]
    legacy_tflops = read(legacy_path)["dense_peak_tflops"]
    legacy_pe = round(legacy_tflops * 1e12 / (2 * hardware["clock_hz"]))
    scenarios = {
        "current": (None, current_issue, current_pe),
        "full_sparse_issue": (None, 1.0, current_pe),
        "half_active_density": (0.03125, current_issue, current_pe),
        "double_active_density": (0.125, current_issue, current_pe),
        "full_issue_half_density": (0.03125, 1.0, current_pe),
        "legacy_peak": (None, current_issue, legacy_pe),
    }
    results = {}
    for scenario, (active_density, utilization, pe_rate) in scenarios.items():
        config = at_pe_rate(hardware, pe_rate)
        backend = {**backends["harp"], "sparse_issue_utilization": utilization}
        rows = {}
        for name, graph in graphs.items():
            profile = dict(profiles[name])
            if active_density is not None:
                profile["active_component_fraction"] = active_density
            tasks = compile_workload(graph, profile, "combined")
            outcome = run(graph, tasks, config, backend)
            h100_ms = inputs[name]["h100_reference_ms"]
            dense = run(graph, compile_workload(graph, profile, "dense"), config, backends["generic"])
            dense_cycles = sum(cycles for stage, cycles in outcome["component_cycles"].items()
                               if stage == "Matrix" or stage.endswith(("_Dense_BF16", "_dense_fallback")))
            rows[name] = {
                **timing_metrics(outcome, config, h100_ms),
                "dense_bf16_busy_ms": dense_cycles / config["clock_hz"] * 1000,
                "workload_sha256": tasks["sha256"],
                "h100_reference_ms": h100_ms,
                "modeled_dense_ms": dense["seconds"] * 1000,
                "speedup_vs_modeled_dense": dense["cycles"] / outcome["cycles"],
            }
        results[scenario] = {
            **aggregate(rows),
            "parameters": {"pe_issues_per_cycle": pe_rate, "sparse_issue_utilization": utilization,
                           "active_component_fraction_override": active_density},
            "geomean_speedup_vs_modeled_dense": geometric_mean(
                row["speedup_vs_modeled_dense"] for row in rows.values()),
        }

    baselines = {}
    for method, module in BASELINES.items():
        profile, _, config, _ = model_inputs(method, normalized=True)
        baselines[method] = {}
        for label, peak in (("current", config["rates"]["pe"]), ("legacy_peak", legacy_pe)):
            resources = at_pe_rate(config, peak)
            rows = {}
            for name, graph in graphs.items():
                phases = module.phases(graph, workload_profile(profile, name))
                outcome = run_graph(graph, resources, phases)
                rows[name] = timing_metrics(outcome, resources, inputs[name]["h100_reference_ms"])
            baselines[method][label] = aggregate(rows)

    report = {
        "schema_version": 1,
        "model": "component_timing_sensitivity",
        "scope": "Unfitted component estimates and optimistic resource bounds",
        "algorithm_profiles_sha256": profile_sha256,
        "inputs_sha256": {path.relative_to(ROOT).as_posix(): digest(path)
                          for path in (PERFORMANCE_INPUTS, hardware_path, backends_path, legacy_path)},
        "harp": results,
        "baselines": baselines,
    }
    write(args.out, report)


if __name__ == "__main__":
    main()
