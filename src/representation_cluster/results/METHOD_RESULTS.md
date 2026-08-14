# Five-capability v2 readout summary

Complete models: **12/12** (qwen3-0.6b, qwen3-1.7b, qwen3-4b, qwen3-8b, qwen3-32b, qwen3.5-9b, llama3.1-8b, deepseek-r1-8b, gemma2-9b, gemma4-12b, gemma4-31b, deepseek-v4-flash).

| Model | DiffMean | PCA | LR |
|---|---:|---:|---:|
| qwen3-0.6b | 0.805 (+0.028) | 0.759 (+0.031) | 0.805 (+0.033) |
| qwen3-1.7b | 0.813 (+0.033) | 0.757 (+0.031) | 0.812 (+0.030) |
| qwen3-4b | 0.830 (+0.031) | 0.773 (+0.032) | 0.831 (+0.034) |
| qwen3-8b | 0.821 (+0.028) | 0.768 (+0.023) | 0.807 (+0.030) |
| qwen3-32b | 0.833 (+0.032) | 0.787 (+0.022) | 0.814 (+0.022) |
| qwen3.5-9b | 0.829 (+0.024) | 0.775 (+0.004) | 0.820 (+0.026) |
| llama3.1-8b | 0.823 (+0.031) | 0.778 (+0.024) | 0.813 (+0.028) |
| deepseek-r1-8b | 0.777 (+0.030) | 0.724 (+0.016) | 0.781 (+0.019) |
| gemma2-9b | 0.825 (+0.028) | 0.784 (+0.039) | 0.809 (+0.011) |
| gemma4-12b | 0.828 (+0.032) | 0.783 (+0.026) | 0.813 (+0.022) |
| gemma4-31b | 0.834 (+0.033) | 0.777 (+0.026) | 0.805 (+0.027) |
| deepseek-v4-flash | 0.751 (+0.022) | 0.699 (+0.013) | 0.787 (+0.023) |

## Repaired capabilities

| Capability | DiffMean | PCA | LR |
|---|---:|---:|---:|
| adversarial_robustness (`cap000`) | 0.924 | 0.836 | 0.977 |
| contamination_robust_generalization (`cap074`) | 0.769 | 0.744 | 0.406 |
| faithful_condensed_summarization (`cap126`) | 0.998 | 0.998 | 1.000 |
| procedural_execution_and_constraint_adherence (`cap139`) | 0.839 | 0.779 | 0.838 |
| argumentative_reasoning_and_persuasion (`cap179`) | 0.988 | 0.937 | 0.999 |

Parentheses in the first table are changes from the preceding repaired corpus.
