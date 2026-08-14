#!/usr/bin/env python3
"""Input-only TF-IDF control for the RepBench pooling experiment.

If lexical features recover the same disjoint-benchmark identities as hidden
states, the result supports benchmark-defined semantic coherence but should not
be presented as evidence unique to a model's internal capacity.
"""

import argparse
import json
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

import pooling_controls_v2 as controls


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--data-file", default=str(controls.DATA / "probe_texts.jsonl")
    )
    parser.add_argument("--max-features", type=int, default=20_000)
    parser.add_argument("--min-df", type=int, default=3)
    parser.add_argument("--split-reps", type=int, default=100)
    parser.add_argument("--null-seeds", type=int, default=100)
    parser.add_argument("--geometry-reps", type=int, default=30)
    parser.add_argument("--cluster-permutations", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument(
        "--out",
        default=str(controls.REPO / "artifacts/results/pooling_controls_v2"),
    )
    return parser.parse_args()


def main():
    args = parse_args()
    texts, cells, real_groups, families, capabilities = controls.load_design(
        args.data_file
    )
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=args.min_df,
        max_df=0.995,
        max_features=args.max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform([row["text"] for row in texts])
    cell_means = np.vstack([
        np.asarray(matrix[cell.rows].mean(axis=0), dtype=np.float32)
        for cell in cells
    ])
    cell_counts = np.asarray([len(cell.rows) for cell in cells], dtype=np.float64)
    result = controls.run_matrix(
        tag="tfidf_word12",
        layer="input",
        cell_means=cell_means,
        cell_counts=cell_counts,
        cells=cells,
        real_groups=real_groups,
        families=families,
        capabilities=capabilities,
        aggregators=controls.AGGREGATORS,
        split_reps=args.split_reps,
        null_seeds=args.null_seeds,
        geometry_reps=args.geometry_reps,
        cluster_permutations=args.cluster_permutations,
        seed=args.seed,
    )
    result["surface_features"] = {
        "type": "word_tfidf",
        "ngram_range": [1, 2],
        "min_df": args.min_df,
        "max_df": 0.995,
        "requested_max_features": args.max_features,
        "realized_features": int(matrix.shape[1]),
        "sublinear_tf": True,
        "row_l2_normalized": True,
    }
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "pooling_controls_v2_tfidf_word12_input.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    temporary.replace(destination)
    top1 = result["real"]["aggregators"]["bench_balanced"]["split_half_retrieval"]["summary"]["top1"]["mean"]
    auc = result["real"]["benchmark_pair_auc"]["auc"]
    print(
        f"TF-IDF features={matrix.shape[1]} pair-AUC={auc:.3f} "
        f"split-half top1={top1:.3f} -> {destination}",
        flush=True,
    )


if __name__ == "__main__":
    main()
