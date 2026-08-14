# RepBench: Compiling Benchmarks into Capability Representations for Large Language Models

**English** | [中文](README_zh.md)

[Paper](https://arxiv.org/abs/2607.28008) · [Data](data/) · [Code](src/representation_cluster/)

RepBench is a data and evaluation layer for representation engineering. It compiles public evaluation benchmarks into a shared taxonomy and tests whether representations learned from several benchmark sources transfer to a held-out target benchmark.

![RepBench pipeline](asset/fig1_pipeline.svg)

## Released corpus

| Item | Count |
|---|---:|
| Benchmark datasets | 337 |
| Probe texts | 44,387 |
| Representation targets | 94 |
| Target families | 13 |
| Benchmarks per target | minimum 2, median 3 |

The corpus is in [`data/probe_texts.jsonl`](data/probe_texts.jsonl). Each row records the text, target, and source dataset. [`data/manifest.jsonl`](data/manifest.jsonl) summarizes the released sources; the audit files document corpus repair and cross-benchmark deduplication.

RepBench labels denote benchmark–target association. They are not item-level claims that every example is a ground-truth instantiation of an atomic latent mechanism.

## Main results

- Increasing the number of source benchmarks improves cross-benchmark retrieval for all 12 models: mean top-1 rises from 0.206 (1-vs-1) to 0.290 (2-vs-2) and 0.339 (3-vs-3).
- Hidden-state target grouping is well above matched random grouping: mean top-1 is 0.120 versus 0.010, and mean pair AUC is 0.755 versus 0.500.
- ARI, NMI, and purity exceed cluster-size-matched random partitions for all 12 models (`p <= 0.01`). Word TF-IDF is a strong but weaker input-only diagnostic (top-1 0.101; pair AUC 0.736).
- The conclusion is stable across benchmark-balanced mean, flat text mean, and geometric median aggregation (top-1 0.120/0.117/0.116); a single-benchmark ablation is weaker (0.095).
- Across the final LOBO grid, mean AUROC is 0.814 for DiffMean, 0.808 for logistic regression, 0.764 for PCA, and 0.662 for J-Lens.
- RepBench substitutions preserve 82.4–91.0% of the intended refusal intervention behavior and 78.2% in the CAA hallucination protocol.

Frozen tables and machine-readable outputs are under [`src/representation_cluster/results/`](src/representation_cluster/results/).

## Figures

![Benchmark-target landscape](asset/fig2_capability_map.svg)

![Pooled representations across Qwen models](asset/fig3_representation_models_qwen.svg)

![Pooled representations across additional models](asset/fig3_representation_models_other.svg)

![Representations before and after cross-benchmark pooling](asset/fig3_representation_pooling.svg)

![Method and model evaluation](asset/fig4_method_model_eval.svg)

## Repository layout

```text
asset/                       figures used by this README
data/                        released corpus, manifest, and audit metadata
src/representation_cluster/  extraction, evaluation, controls, and frozen results
```

Large derived artifacts such as hidden states, model weights, direction tensors, and generations are intentionally excluded. Public benchmark licensing and redistribution terms remain those of the original dataset providers; use the manifest for provenance and reconstruct restricted sources from their official releases.

## Quick start

```bash
python3 -m pip install -r src/representation_cluster/requirements.txt

# Extract last-token hidden states. Use one shard per GPU if needed.
python3 src/representation_cluster/scripts/extract_hidden.py \
  --model <huggingface-model-or-local-path> --tag mymodel

# Run LOBO probing and method comparison.
python3 src/representation_cluster/scripts/probe_clusters.py --tag mymodel
python3 src/representation_cluster/scripts/method_compare.py --tag mymodel
```

See [`src/representation_cluster/README.md`](src/representation_cluster/README.md) for controls, scaling experiments, and external-utility substitutions.

## License

Code is licensed under Apache-2.0. RepBench-authored taxonomy, annotations, metadata, documentation, results, and figures are licensed under CC BY 4.0. Third-party benchmark texts retain their original licenses and terms. See [`LICENSING.md`](LICENSING.md) for the exact scope.

## Citation

```bibtex
@article{li2026repbench,
  title   = {RepBench: Compiling Benchmarks into Capability Representations
             for Large Language Models},
  author  = {Li, Yanshi and Bai, Xueru and Liu, Shuman and Zhang, Long},
  journal = {arXiv preprint arXiv:2607.28008},
  year    = {2026}
}
```
