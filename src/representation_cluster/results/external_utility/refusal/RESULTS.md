# Refusal-direction substitution

The released lightweight outputs reproduce the paper's primary substitution comparison.

| Direction source | JailbreakBench probe AUROC | HarmBench probe AUROC |
|---|---:|---:|
| Original control data | 1.0000 | 0.9987 |
| RepBench substitution | 0.9996 | 0.9988 |

Across five refusal interventions, the RepBench substitution preserves 82.4–91.0% of the intended target behavior. Baseline behavior is 0–5%, while the original intervention reaches 99–100%.

`original/` and `repbench/` contain the corresponding lightweight metadata, probe results, and aggregate generation results. Large direction tensors and raw generations are intentionally excluded.
