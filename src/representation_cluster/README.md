# RepBench representation pipeline

This directory contains the public extraction, leave-one-benchmark-out (LOBO) evaluation, control experiments, and frozen result summaries used by RepBench.

## Environment

```bash
python3 -m pip install -r requirements.txt
```

Commands below are run from the repository root. Model weights and generated artifacts are not committed; by default, new outputs go under the ignored `artifacts/` directory.

## Core evaluation

```bash
# Hidden-state extraction; --shard/--nshards can distribute work across GPUs.
python3 src/representation_cluster/scripts/extract_hidden.py \
  --model <huggingface-model-or-local-path> --tag mymodel

# DiffMean LOBO evaluation.
python3 src/representation_cluster/scripts/probe_clusters.py --tag mymodel

# DiffMean, logistic regression, and PCA comparison.
python3 src/representation_cluster/scripts/method_compare.py --tag mymodel

# Aggregate method-specific best observed depths.
python3 src/representation_cluster/scripts/summarize_four_method_best_depth.py
```

LOBO holds out each target-positive benchmark in turn. The negative pool is example-disjoint but may reuse benchmark sources across train and test.

## Controls and diagnostics

```bash
# Random grouping, matched random clustering, TF-IDF, and pooling sensitivity.
python3 src/representation_cluster/scripts/pooling_controls_v2.py
python3 src/representation_cluster/scripts/surface_controls_v2.py
python3 src/representation_cluster/scripts/summarize_controls_v2.py

# Paired 1-vs-1, 2-vs-2, and 3-vs-3 benchmark-count scaling.
python3 src/representation_cluster/scripts/benchmark_count_scaling.py
```

The pooling experiment includes benchmark-balanced mean, flat text mean, geometric median, and single-benchmark ablation. Its frozen results are in [`results/controls/`](results/controls/); scaling results are in [`results/benchmark_count_scaling/`](results/benchmark_count_scaling/).

## External-utility substitutions

The public scripts reconstruct the lightweight inputs and evaluate RepBench data in two published intervention protocols:

```bash
python3 src/representation_cluster/scripts/build_refusal_substitution_data.py --help
python3 src/representation_cluster/scripts/run_refusal_substitution.py --help
python3 src/representation_cluster/scripts/crawl_external_utility_v2.py --help
python3 src/representation_cluster/scripts/build_external_utility_v2.py --help
python3 src/representation_cluster/scripts/run_caa_hallucination_substitution.py --help
```

Official upstream repositories and model paths must be supplied locally. Frozen lightweight outputs are under [`results/external_utility/`](results/external_utility/); model weights, hidden states, direction tensors, and raw generations are excluded.

## Frozen results

- [`results/METHOD_RESULTS.md`](results/METHOD_RESULTS.md): final repaired-target readout summary.
- [`results/four_method_best_depth.json`](results/four_method_best_depth.json): four-method best-depth aggregate.
- [`results/common_grid/`](results/common_grid/): final per-layer DiffMean/PCA/LR grids.
- [`results/jlens/`](results/jlens/): final J-Lens outputs.
- [`results/controls/`](results/controls/): random and lexical controls plus aggregation sensitivity.
- [`results/benchmark_count_scaling/`](results/benchmark_count_scaling/): benchmark-count scaling.
- [`results/external_utility/`](results/external_utility/): refusal and CAA substitutions.
- [`results/lexical_control/`](results/lexical_control/): lexical audit.

Benchmark datasets retain their original licenses and terms. Consult [`../../data/manifest.jsonl`](../../data/manifest.jsonl) for provenance.
