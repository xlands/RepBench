# Benchmark-count scaling diagnostic

Fixed candidate set: 16 capabilities with at least 6 distinct benchmark cells. Splits are paired and nested; only the number of benchmarks per half changes.

| Representation | Layer | top-1 1v1 | top-1 2v2 | top-1 3v3 | Δ 3v3−1v1 |
|---|---:|---:|---:|---:|---:|
| qwen3-0.6b | 28 | 0.212 | 0.293 | 0.340 | +0.128 |
| qwen3-1.7b | 21 | 0.203 | 0.297 | 0.361 | +0.158 |
| qwen3-4b | 18 | 0.213 | 0.292 | 0.339 | +0.125 |
| qwen3-8b | 36 | 0.202 | 0.285 | 0.328 | +0.126 |
| qwen3.5-9b | 32 | 0.210 | 0.288 | 0.336 | +0.126 |
| llama3.1-8b | 32 | 0.200 | 0.306 | 0.365 | +0.165 |
| gemma2-9b | 42 | 0.209 | 0.297 | 0.349 | +0.140 |
| gemma4-12b | 36 | 0.225 | 0.307 | 0.373 | +0.147 |
| gemma4-31b | 30 | 0.212 | 0.296 | 0.352 | +0.140 |
| deepseek-r1-8b | 18 | 0.198 | 0.267 | 0.302 | +0.105 |
| deepseek-v4-flash | 22 | 0.183 | 0.255 | 0.289 | +0.106 |
| tfidf_word12 | input | 0.180 | 0.259 | 0.306 | +0.126 |
| qwen3-32b | 64 | 0.199 | 0.295 | 0.339 | +0.140 |

## Macro result

- Hidden-state mean top-1: 0.206 -> 0.290 -> 0.339.
- Mean hidden-state 3v3−1v1 change: +0.134; models improving: 12/12.
- Chance top-1 for the fixed candidate set: 0.0625.
- This is a conditional scaling diagnostic on the well-supported subset, not a replacement for the 94-way formal result.

Eligible capabilities:

cap005, cap026, cap037, cap043, cap045, cap046, cap054, cap075, cap077, cap088, cap091, cap094, cap108, cap113, cap131, cap165
