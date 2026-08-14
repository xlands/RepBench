# Summarization shared-suffix control

The three repaired summarization cells originally ended with the same instruction,
`Summarize it faithfully and concisely.` This control replaces only that sentence
with benchmark-specific, semantically equivalent instructions. Source documents,
benchmark cells, negatives, LOBO splits, models, estimators, and the method-specific
layers selected by the main experiment remain fixed.

| Model | Method | Frozen layer | Shared instruction | Paraphrased instructions | Delta |
|---|---|---:|---:|---:|---:|
| Qwen3-0.6B | DiffMean | 14 | 1.0000 | 1.0000 | -0.0000 |
| Qwen3-0.6B | PCA | 21 | 1.0000 | 0.9947 | -0.0053 |
| Qwen3-0.6B | LR | 7 | 1.0000 | 0.9998 | -0.0002 |
| Gemma-2-9B | DiffMean | 42 | 0.9985 | 0.9978 | -0.0007 |
| Gemma-2-9B | PCA | 10 | 1.0000 | 0.9993 | -0.0007 |
| Gemma-2-9B | LR | 21 | 1.0000 | 0.9993 | -0.0007 |
| Llama-3.1-8B | DiffMean | 32 | 1.0000 | 0.9999 | -0.0001 |
| Llama-3.1-8B | PCA | 16 | 1.0000 | 1.0000 | 0.0000 |
| Llama-3.1-8B | LR | 8 | 1.0000 | 1.0000 | 0.0000 |

Conclusion: near-ceiling summarization transfer persists without an exact shared
terminal suffix across three model families and three readouts. This control rules
out the exact-suffix shortcut; it does not claim to eliminate every possible lexical
or topical signal.

The frozen transformation and source counts are recorded in `audit.json`; exact
per-layer and per-benchmark values are in `method_evaluation/`.
