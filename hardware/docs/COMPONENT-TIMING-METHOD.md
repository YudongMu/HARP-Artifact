# Component service timing

The original HARP simulator was calibrated against RTL according to the authors. The main performance experiment reads fixed `service_rates` from each accelerator's [component configuration](../configs/baseline-components/), including [HARP](../configs/baseline-components/harp.json). These effective scheduling rates cover PE, vector, HBM and accelerator-specific engines in work units per modeled cycle. Each accelerator uses the same rates for all six workloads.

Run from the repository root with a new output path.

```bash
python3 -B -m hardware.component_study --fixed --out results/component-rtl/evaluation.json
```

The evaluator compiles the workload graph with the [updated profiles](../workloads/harp/component-profile-update/). For each component task, it computes `ceil(work_units / service_rate)` cycles. The scheduler then resolves dependencies, resource contention and overlap, and accumulates repeated layers and forwards. The resulting schedule supplies `effective_cycles` directly. Latency in milliseconds is `1000 * effective_cycles / clock_hz`. Dividing each configured H100 latency by the modeled latency gives its speedup. The six-workload aggregate is their geometric mean.

The report includes the profile hash and a fingerprint of the component configuration files. The [source manifest](../../manifests/source-tree.sha256) records their individual hashes. Hardware capacities, workload counts and the clock frequency use their existing configurations. The archived release workflow and sensitivity study read the hardware and diagnostic `rates` entries.

The HARP geometric mean is **12.059703×**. Moving calibration into component service rates changes per-task integer rounding. Across all 36 accelerator/workload pairs, the maximum relative change in cycles or latency from the previous evaluation is **0.018064%**, within the 5% acceptance tolerance.
