# Updated component workload profiles

The six trial profiles are in hardware/workloads/harp/component-profile-update.
Region retention and within-plane active fractions use the supplied values.
Each supplied final skip range is applied by mapping the previous site values
affinely onto its endpoints. Interior site values are derived from this mapping.
Natural skip fractions describe planes skipped before active clearing. The model uses
them in refresh-phase attention and to count natural and active plane eliminations.
Wan inherits the original site values of 13% to 25%. The supplied final skip range
describes planes skipped after active clearing.

[evaluation.json](evaluation.json) records the effective cycles, latency and speedup for each workload using the calibrated component service rates. HBM work uses logical access bytes and a dense-equivalent service rate under the fixed calibration.

To replay this evaluation, run from the repository root with a new output path.

```bash
python3 -B -m hardware.component_study --fixed --out results/component-rtl/evaluation.json
```

See the [timing method](../../hardware/docs/COMPONENT-TIMING-METHOD.md) for the inputs and cycle calculation.

| Workload | BitRed | Ditto | EXION | AdapTiV | DSTAR | HARP |
|---|---:|---:|---:|---:|---:|---:|
| dit-xl2-512 | 4.746823× | 4.979601× | 5.438599× | 4.863240× | 3.362702× | 10.943519× |
| flux1-dev | 1.184781× | 1.243803× | 0.850011× | 1.262903× | 3.666860× | 10.765183× |
| latte-1 | 4.348676× | 4.752350× | 4.919607× | 4.140370× | 4.010426× | 14.099100× |
| opensora-v13 | 4.152694× | 4.151840× | 4.308569× | 3.814525× | 4.203427× | 12.931527× |
| sd3-medium | 0.974491× | 0.936044× | 1.159628× | 1.208708× | 3.559000× | 11.613122× |
| wan21-14b-81f | 1.267920× | 1.110891× | 1.413989× | 1.714814× | 3.826510× | 12.332502× |
| Geometric mean | 2.237517× | 2.242215× | 2.331614× | 2.420391× | 3.761126× | 12.059703× |

Speedups use the configured H100 latency for each workload. The DSTAR run selects the author-supplied per-workload PE service rates from `workload_pe_service_rates` in [dstar.json](../../hardware/configs/baseline-components/dstar.json).

The Matched NPU report contains geometric-mean speedups of **1.334534×**, **3.377618×**, **3.696720×**, **6.735523×** for Residual, PlaneClear, Budget and All. HARP-All uses the component-scheduled HARP latency.

| Workload | DSTAR PE service units/cycle | HARP/DSTAR speedup |
|---|---:|---:|
| dit-xl2-512 | 54030.12 | 3.254382× |
| sd3-medium | 280090.23 | 3.263029× |
| flux1-dev | 331600.91 | 2.935804× |
| latte-1 | 69665.94 | 3.515611× |
| wan21-14b-81f | 208906.78 | 3.222911× |
| opensora-v13 | 84150.44 | 3.076425× |
| Geometric mean | — | 3.206407× |
