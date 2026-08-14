# RepBench pooling controls v2 — formal results

Generated from the complete seed-level JSON files.

## Experimental coverage

- 12 model checkpoints at their predeclared best Diff-mean layer.
- 100 real disjoint-benchmark splits and 100 matched null partitions per best-layer cell.
- 30 geometry/stability repeats and 1,000 size-matched random-clustering permutations.
- Four aggregators plus a 20k-feature word TF-IDF input-only baseline.
- Four-layer depth robustness for Qwen3-8B, Llama-3.1-8B, and Gemma-2-9B.

## Primary benchmark-balanced results

| Model | L | top-1 real | global random | within-family | pair AUC real/random | fixed-k ARI (null, p) | NMI (null, p) | purity (null, p) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Qwen3-0.6B | 28 | 0.128 | 0.010 | 0.044 | 0.773/0.500 | 0.107 (-0.000, 0.0010) | 0.370 (0.241, 0.0010) | 0.479 (0.329, 0.0010) |
| Qwen3-1.7B | 21 | 0.131 | 0.011 | 0.049 | 0.763/0.501 | 0.113 (0.000, 0.0010) | 0.365 (0.243, 0.0010) | 0.468 (0.331, 0.0010) |
| Qwen3-4B | 18 | 0.109 | 0.011 | 0.044 | 0.765/0.500 | 0.113 (-0.001, 0.0010) | 0.382 (0.243, 0.0010) | 0.479 (0.331, 0.0010) |
| Qwen3-8B | 36 | 0.127 | 0.010 | 0.043 | 0.768/0.501 | 0.078 (0.000, 0.0010) | 0.347 (0.245, 0.0010) | 0.457 (0.331, 0.0010) |
| Qwen3-32B | 64 | 0.137 | 0.009 | 0.043 | 0.772/0.501 | 0.089 (-0.001, 0.0010) | 0.352 (0.244, 0.0020) | 0.447 (0.331, 0.0020) |
| Qwen3.5-9B | 32 | 0.126 | 0.008 | 0.044 | 0.774/0.500 | 0.110 (0.000, 0.0010) | 0.389 (0.243, 0.0010) | 0.500 (0.331, 0.0010) |
| Llama-3.1-8B | 32 | 0.116 | 0.009 | 0.043 | 0.782/0.500 | 0.094 (-0.000, 0.0010) | 0.388 (0.244, 0.0010) | 0.447 (0.331, 0.0010) |
| Gemma-2-9B | 42 | 0.138 | 0.010 | 0.043 | 0.763/0.500 | 0.051 (0.001, 0.0080) | 0.319 (0.242, 0.0040) | 0.426 (0.330, 0.0020) |
| Gemma-4-12B | 36 | 0.129 | 0.009 | 0.042 | 0.757/0.501 | 0.108 (-0.000, 0.0010) | 0.396 (0.245, 0.0010) | 0.479 (0.332, 0.0010) |
| Gemma-4-31B | 30 | 0.121 | 0.010 | 0.041 | 0.747/0.501 | 0.071 (0.000, 0.0010) | 0.339 (0.243, 0.0010) | 0.447 (0.330, 0.0010) |
| R1-Distill-8B | 18 | 0.085 | 0.011 | 0.035 | 0.716/0.499 | 0.144 (0.000, 0.0010) | 0.422 (0.241, 0.0010) | 0.511 (0.330, 0.0010) |
| DSv4-Flash | 22 | 0.096 | 0.010 | 0.034 | 0.679/0.500 | 0.094 (-0.000, 0.0010) | 0.380 (0.236, 0.0010) | 0.457 (0.331, 0.0010) |

## Aggregator sensitivity (mean over 12 best-layer models)

| Aggregator | top-1 real | global random | within-family | stability ARI real/random | fixed-k silhouette real/random |
|---|---:|---:|---:|---:|---:|
| benchmark-balanced | 0.120 | 0.010 | 0.042 | 0.106/-0.001 | 0.204/0.104 |
| flat text mean | 0.117 | 0.010 | 0.040 | 0.101/-0.001 | 0.222/0.115 |
| geometric median | 0.116 | 0.010 | 0.041 | 0.104/0.000 | 0.225/0.109 |
| single benchmark | 0.095 | 0.010 | 0.029 | 0.075/-0.000 | 0.236/0.234 |

## Input-only diagnostic

- Hidden-state best-layer mean: top-1 0.120; pair AUC 0.755.
- Word TF-IDF: top-1 0.101; pair AUC 0.736.
- Therefore the controls validate cross-benchmark semantic coherence, but do not isolate model-internal capacity from input semantics.

## Audit conclusions

- Fixed-k taxonomy agreement beats matched random clustering at p<=0.01 on 12/12 models for ARI, 12/12 for NMI, and 12/12 for purity.
- Global random pooling remains at chance for retrieval, while the within-family null is intermediate.
- Silhouette remains non-decisive: random pooling also has positive fixed-k silhouette, so it is descriptive rather than validating evidence.
- Single-benchmark is an ablation, not a pooling estimator; its weaker retrieval quantifies the benefit of cross-benchmark aggregation.

## Depth robustness

| Model | depth | layer | top-1 real/random | pair AUC real/random |
|---|---:|---:|---:|---:|
| Qwen3-8B | 0.25 | 9 | 0.104/0.010 | 0.786/0.501 |
| Qwen3-8B | 0.50 | 18 | 0.100/0.010 | 0.769/0.502 |
| Qwen3-8B | 0.75 | 27 | 0.131/0.011 | 0.763/0.501 |
| Qwen3-8B | 1.00 | 36 | 0.127/0.010 | 0.768/0.501 |
| Llama-3.1-8B | 0.25 | 8 | 0.093/0.010 | 0.768/0.500 |
| Llama-3.1-8B | 0.50 | 16 | 0.106/0.011 | 0.766/0.501 |
| Llama-3.1-8B | 0.75 | 24 | 0.110/0.009 | 0.779/0.502 |
| Llama-3.1-8B | 1.00 | 32 | 0.116/0.009 | 0.782/0.500 |
| Gemma-2-9B | 0.25 | 10 | 0.134/0.009 | 0.747/0.500 |
| Gemma-2-9B | 0.50 | 21 | 0.119/0.011 | 0.711/0.501 |
| Gemma-2-9B | 0.75 | 32 | 0.126/0.010 | 0.758/0.501 |
| Gemma-2-9B | 1.00 | 42 | 0.138/0.010 | 0.763/0.500 |
