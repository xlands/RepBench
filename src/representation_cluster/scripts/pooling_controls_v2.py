#!/usr/bin/env python3
"""Strict random-pooling and random-clustering controls for RepBench.

This replacement for pooling_baselines.py separates two questions:

1. Grouping validity: do disjoint benchmarks assigned to the same capability
   recover a shared direction, while matched random groupings fail?
2. Clustering validity: does clustering the 94 real capability vectors agree
   with the taxonomy more than a size-matched random cluster assignment?

The random-pooling unit is a (capability, benchmark) cell. Null groups preserve
the exact number of cells in every real group and may not contain the same
underlying dataset twice. Random-clustering permutations preserve the observed
KMeans cluster sizes exactly. Every seed-level result is retained in JSON.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import (
    adjusted_rand_score,
    normalized_mutual_info_score,
    roc_auc_score,
    silhouette_score,
)


REPO = Path(__file__).resolve().parents[3]
DATA = REPO / "data"
K_GRID = [3, 4, 5, 6, 7, 8, 10, 12, 15, 20, 25, 30]
AGGREGATORS = ("bench_balanced", "flat_mean", "geometric_median", "single_bench")
NULL_SCHEMES = ("random_global", "random_within_family")


@dataclass(frozen=True)
class Cell:
    cell_id: int
    capability: str
    family: str
    dataset_id: str
    rows: np.ndarray


def load_design(data_file=None):
    data_file = Path(data_file) if data_file else DATA / "probe_texts.jsonl"
    with data_file.open() as handle:
        texts = [json.loads(line) for line in handle]
    with (DATA / "experiment_clusters.jsonl").open() as handle:
        meta = [json.loads(line) for line in handle]
    family_of = {row["cluster_id"]: row["family"] for row in meta}
    rows_by_cell = defaultdict(list)
    for row_id, text_row in enumerate(texts):
        for capability in text_row["clusters"]:
            rows_by_cell[(capability, text_row["dataset_id"])].append(row_id)

    capabilities = sorted({capability for capability, _ in rows_by_cell})
    datasets_by_capability = defaultdict(list)
    for capability, dataset_id in rows_by_cell:
        datasets_by_capability[capability].append(dataset_id)

    cells, groups, families = [], [], []
    for capability in capabilities:
        group = []
        for dataset_id in sorted(datasets_by_capability[capability]):
            cell_id = len(cells)
            cells.append(Cell(
                cell_id,
                capability,
                family_of[capability],
                dataset_id,
                np.asarray(rows_by_cell[(capability, dataset_id)], dtype=np.int64),
            ))
            group.append(cell_id)
        if len(group) < 2:
            raise ValueError(f"{capability} has only {len(group)} benchmark cells")
        groups.append(group)
        families.append(family_of[capability])
    validate_groups(groups, cells, [len(group) for group in groups])
    return texts, cells, groups, families, capabilities


def load_hidden(hidden_dir, tag, layer, uid_order, delta_hidden_dir=None):
    position = {uid: i for i, uid in enumerate(uid_order)}
    hidden = None
    seen = np.zeros(len(uid_order), dtype=bool)
    directories = [Path(hidden_dir) / tag]
    if delta_hidden_dir:
        directories.append(Path(delta_hidden_dir) / tag)
    for directory in directories:
        for uid_file in sorted(directory.glob("uids_*.json")):
            shard = uid_file.stem.split("_")[1]
            hidden_file = directory / f"h_{shard}_L{layer}.npy"
            if not hidden_file.exists():
                raise FileNotFoundError(hidden_file)
            uids = json.loads(uid_file.read_text())
            values = np.load(hidden_file).astype(np.float32)
            if hidden is None:
                hidden = np.zeros((len(uid_order), values.shape[1]), dtype=np.float32)
            kept = [(i, position[uid]) for i, uid in enumerate(uids) if uid in position]
            if not kept:
                continue
            source_ids = np.asarray([source for source, _ in kept], dtype=np.int64)
            row_ids = np.asarray([target for _, target in kept], dtype=np.int64)
            hidden[row_ids] = values[source_ids]
            seen[row_ids] = True
    if hidden is None:
        raise FileNotFoundError(f"no hidden-state shards found in {directory}")
    if not seen.all():
        raise RuntimeError(f"{tag} L{layer}: {(~seen).sum()} texts are missing")
    hidden -= hidden.mean(axis=0)
    scale = hidden.std(axis=0)
    hidden /= np.where(scale > 1e-6, scale, 1.0)
    return hidden


def cell_statistics(hidden, cells):
    means = np.stack([hidden[cell.rows].mean(axis=0) for cell in cells]).astype(np.float32)
    counts = np.asarray([len(cell.rows) for cell in cells], dtype=np.float64)
    return means, counts


def validate_groups(groups, cells, expected_sizes=None):
    flat = [cell_id for group in groups for cell_id in group]
    if sorted(flat) != list(range(len(cells))):
        raise AssertionError("groups must partition every cell exactly once")
    if expected_sizes is not None and [len(group) for group in groups] != list(expected_sizes):
        raise AssertionError("per-group benchmark-cell counts changed")
    for group in groups:
        datasets = [cells[cell_id].dataset_id for cell_id in group]
        if len(datasets) != len(set(datasets)):
            raise AssertionError("a group contains one underlying dataset twice")


def _partition_pool(pool, targets, sizes, cells, rng, max_restarts=200):
    """Fill fixed-size groups, repairing repeated-dataset collisions."""
    if sum(sizes[group_id] for group_id in targets) != len(pool):
        raise ValueError("pool size does not match target slots")
    pool = np.asarray(pool, dtype=np.int64)
    for _ in range(max_restarts):
        shuffled = rng.permutation(pool).tolist()
        candidate, offset = {}, 0
        for group_id in targets:
            size = sizes[group_id]
            candidate[group_id] = shuffled[offset:offset + size]
            offset += size
        for _repair in range(20_000):
            collision = None
            for group_id in targets:
                counts = Counter(cells[cell_id].dataset_id for cell_id in candidate[group_id])
                duplicate = next((dataset for dataset, n in counts.items() if n > 1), None)
                if duplicate is not None:
                    position = next(
                        pos for pos, cell_id in enumerate(candidate[group_id])
                        if cells[cell_id].dataset_id == duplicate
                    )
                    collision = (group_id, position)
                    break
            if collision is None:
                return candidate
            group_a, pos_a = collision
            cell_a = candidate[group_a][pos_a]
            dataset_a = cells[cell_a].dataset_id
            datasets_a = {
                cells[cell_id].dataset_id
                for pos, cell_id in enumerate(candidate[group_a]) if pos != pos_a
            }
            swapped = False
            for group_b_raw in rng.permutation([g for g in targets if g != group_a]):
                group_b = int(group_b_raw)
                for pos_b_raw in rng.permutation(len(candidate[group_b])):
                    pos_b = int(pos_b_raw)
                    cell_b = candidate[group_b][pos_b]
                    dataset_b = cells[cell_b].dataset_id
                    datasets_b = {
                        cells[cell_id].dataset_id
                        for pos, cell_id in enumerate(candidate[group_b]) if pos != pos_b
                    }
                    if dataset_b in datasets_a or dataset_a in datasets_b:
                        continue
                    candidate[group_a][pos_a], candidate[group_b][pos_b] = cell_b, cell_a
                    swapped = True
                    break
                if swapped:
                    break
            if not swapped:
                break
    raise RuntimeError("could not construct a collision-free random partition")


def random_partition(real_groups, cells, families, scheme, rng):
    sizes = [len(group) for group in real_groups]
    result = [None] * len(real_groups)
    if scheme == "random_global":
        filled = _partition_pool(
            list(range(len(cells))), list(range(len(real_groups))), sizes, cells, rng
        )
        for group_id, group in filled.items():
            result[group_id] = group
    elif scheme == "random_within_family":
        for family in sorted(set(families)):
            targets = [i for i, value in enumerate(families) if value == family]
            pool = [cell.cell_id for cell in cells if cell.family == family]
            filled = _partition_pool(pool, targets, sizes, cells, rng)
            for group_id, group in filled.items():
                result[group_id] = group
    else:
        raise ValueError(f"unknown null scheme: {scheme}")
    groups = [list(group) for group in result if group is not None]
    if len(groups) != len(real_groups):
        raise AssertionError("a null partition left an empty group")
    validate_groups(groups, cells, sizes)
    return groups


def geometric_median(values, max_iter=128, tolerance=1e-6):
    estimate = values.mean(axis=0)
    for _ in range(max_iter):
        distance = np.linalg.norm(values - estimate, axis=1)
        if np.any(distance < 1e-10):
            return values[np.argmin(distance)]
        weight = 1.0 / distance
        updated = (values * weight[:, None]).sum(axis=0) / weight.sum()
        if np.linalg.norm(updated - estimate) <= tolerance * (1.0 + np.linalg.norm(estimate)):
            return updated
        estimate = updated
    return estimate


def aggregate(group, cell_means, cell_counts, method, rng):
    ids = np.asarray(group, dtype=np.int64)
    values = cell_means[ids]
    if method == "bench_balanced":
        return values.mean(axis=0)
    if method == "flat_mean":
        return np.average(values, axis=0, weights=cell_counts[ids])
    if method == "geometric_median":
        return values.mean(axis=0) if len(values) < 3 else geometric_median(values)
    if method == "single_bench":
        return values[int(rng.integers(len(values)))]
    raise ValueError(method)


def l2_normalize(values):
    return values / np.maximum(np.linalg.norm(values, axis=1, keepdims=True), 1e-12)


def pooled_vectors(groups, cell_means, cell_counts, method, seed):
    vectors = []
    for group_id, group in enumerate(groups):
        rng = np.random.default_rng(seed * 1_000_003 + group_id * 9_973 + 17)
        vectors.append(aggregate(group, cell_means, cell_counts, method, rng))
    return l2_normalize(np.stack(vectors).astype(np.float32))


def geometry_coordinates(unit_vectors):
    """Match the released pipeline: unit-normalize, then center."""
    return np.ascontiguousarray(unit_vectors - unit_vectors.mean(axis=0), dtype=np.float32)


def compact_exact(values):
    """Exact row-space coordinates from the small row Gram matrix.

    There are only 94 rows but 2k--20k columns. Eigendecomposing the 94x94
    Gram matrix preserves all pairwise inner products while avoiding a
    repeated tall-matrix SVD.
    """
    values64 = np.asarray(values, dtype=np.float64)
    gram = values64 @ values64.T
    eigenvalues, eigenvectors = np.linalg.eigh(gram)
    largest = max(float(eigenvalues[-1]), 1.0)
    keep = eigenvalues > largest * 1e-12
    coordinates = eigenvectors[:, keep] * np.sqrt(eigenvalues[keep])
    return np.ascontiguousarray(coordinates.astype(np.float32))


def kmeans_compact(compact, k, seed, n_init=10):
    return KMeans(
        n_clusters=k, n_init=n_init, random_state=seed
    ).fit_predict(compact)


def kmeans_labels(coordinates, k, seed, n_init=10):
    return kmeans_compact(compact_exact(coordinates), k, seed, n_init)


def silhouette_at_k(unit_vectors, k, seed):
    coordinates = geometry_coordinates(unit_vectors)
    labels = kmeans_labels(coordinates, k, seed)
    return {
        "k": int(k),
        "silhouette_cosine": float(silhouette_score(coordinates, labels, metric="cosine")),
        "cluster_sizes": sorted(Counter(map(int, labels)).values(), reverse=True),
    }


def silhouette_sweep(unit_vectors, seed):
    coordinates = geometry_coordinates(unit_vectors)
    compact = compact_exact(coordinates)
    scores, labels_by_k = {}, {}
    for k in K_GRID:
        labels = kmeans_compact(compact, k, seed)
        labels_by_k[k] = labels
        scores[k] = float(silhouette_score(coordinates, labels, metric="cosine"))
    best_k = max(scores, key=scores.get)
    return {
        "grid": K_GRID,
        "scores": {str(k): scores[k] for k in K_GRID},
        "best_k": int(best_k),
        "best_silhouette": scores[best_k],
        "interior": bool(best_k not in (min(K_GRID), max(K_GRID))),
        "labels": labels_by_k[best_k],
    }


def purity(predicted, truth):
    predicted, truth = np.asarray(predicted), np.asarray(truth)
    correct = 0
    for label in np.unique(predicted):
        _, counts = np.unique(truth[predicted == label], return_counts=True)
        correct += int(counts.max())
    return float(correct / len(predicted))


def agreement_metrics(predicted, truth):
    return {
        "ari": float(adjusted_rand_score(truth, predicted)),
        "nmi": float(normalized_mutual_info_score(truth, predicted)),
        "purity": purity(predicted, truth),
    }


def scalar_summary(values):
    array = np.asarray(values, dtype=np.float64)
    return {
        "mean": float(array.mean()),
        "std": float(array.std(ddof=1)) if len(array) > 1 else 0.0,
        "median": float(np.median(array)),
        "q025": float(np.quantile(array, 0.025)),
        "q975": float(np.quantile(array, 0.975)),
        "min": float(array.min()),
        "max": float(array.max()),
        "n": int(len(array)),
    }


def summarize_records(records):
    if not records:
        return {}
    keys = sorted(set.intersection(*(set(record) for record in records)))
    return {
        key: scalar_summary([float(record[key]) for record in records])
        for key in keys
        if all(isinstance(record[key], (int, float)) and not isinstance(record[key], bool)
               for record in records)
    }


def random_clustering_test(predicted, truth, permutations, seed):
    observed = agreement_metrics(predicted, truth)
    rng = np.random.default_rng(seed)
    null = {metric: [] for metric in observed}
    for _ in range(permutations):
        metrics = agreement_metrics(rng.permutation(predicted), truth)
        for metric, value in metrics.items():
            null[metric].append(value)
    output = {
        "n_permutations": permutations,
        "observed_cluster_sizes": sorted(Counter(map(int, predicted)).values(), reverse=True),
        "metrics": {},
    }
    for metric, observed_value in observed.items():
        null_values = np.asarray(null[metric])
        output["metrics"][metric] = {
            "observed": observed_value,
            "null": scalar_summary(null_values),
            "effect_over_null_mean": float(observed_value - null_values.mean()),
            "p_one_sided": float(
                (1 + np.count_nonzero(null_values >= observed_value)) / (permutations + 1)
            ),
        }
    return output


def make_disjoint_split(groups, cells, seed):
    rng, split = np.random.default_rng(seed), []
    for group in groups:
        shuffled = rng.permutation(np.asarray(sorted(group), dtype=np.int64)).tolist()
        midpoint = len(shuffled) // 2
        left, right = shuffled[:midpoint], shuffled[midpoint:]
        if not left or not right:
            raise AssertionError("every group must have at least two cells")
        left_ds = {cells[cell_id].dataset_id for cell_id in left}
        right_ds = {cells[cell_id].dataset_id for cell_id in right}
        if left_ds & right_ds:
            raise AssertionError("split halves share an underlying dataset")
        split.append((left, right))
    return split


def split_vectors(split, cell_means, cell_counts, method, seed):
    left_vectors, right_vectors = [], []
    for group_id, (left, right) in enumerate(split):
        left_rng = np.random.default_rng(seed * 2_000_003 + group_id * 9_973 + 101)
        right_rng = np.random.default_rng(seed * 2_000_003 + group_id * 9_973 + 211)
        left_vectors.append(aggregate(left, cell_means, cell_counts, method, left_rng))
        right_vectors.append(aggregate(right, cell_means, cell_counts, method, right_rng))
    return (
        l2_normalize(np.stack(left_vectors).astype(np.float32)),
        l2_normalize(np.stack(right_vectors).astype(np.float32)),
    )


def evaluate_split(split, cell_means, cell_counts, method, seed, cluster_k=None):
    left, right = split_vectors(split, cell_means, cell_counts, method, seed)
    common_mean = np.concatenate([left, right], axis=0).mean(axis=0)
    left_retrieval = l2_normalize(left - common_mean)
    right_retrieval = l2_normalize(right - common_mean)
    similarities = left_retrieval @ right_retrieval.T
    ranks = 1 + np.sum(similarities > similarities.diagonal()[:, None], axis=1)
    result = {
        "top1": float(np.mean(ranks == 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
    }
    if cluster_k is None:
        return result
    left_labels = kmeans_labels(geometry_coordinates(left), cluster_k, seed)
    right_labels = kmeans_labels(geometry_coordinates(right), cluster_k, seed + 10_000)
    result.update({
        "ari": float(adjusted_rand_score(left_labels, right_labels)),
        "nmi": float(normalized_mutual_info_score(left_labels, right_labels)),
        "purity": float(
            0.5 * (purity(left_labels, right_labels) + purity(right_labels, left_labels))
        ),
    })
    return result


def benchmark_pair_auc(groups, cell_means):
    normalized = l2_normalize(cell_means - cell_means.mean(axis=0))
    similarity = normalized @ normalized.T
    group_label = np.empty(len(cell_means), dtype=np.int64)
    for group_id, group in enumerate(groups):
        group_label[np.asarray(group, dtype=np.int64)] = group_id
    upper_i, upper_j = np.triu_indices(len(cell_means), k=1)
    truth = group_label[upper_i] == group_label[upper_j]
    return {
        "auc": float(roc_auc_score(truth.astype(np.int8), similarity[upper_i, upper_j])),
        "n_positive_pairs": int(truth.sum()),
        "n_negative_pairs": int((~truth).sum()),
    }


def real_results(real_groups, cells, families, cell_means, cell_counts,
                 aggregators, split_reps, geometry_reps,
                 cluster_permutations, seed):
    family_k = len(set(families))
    output = {
        "benchmark_pair_auc": benchmark_pair_auc(real_groups, cell_means),
        "aggregators": {},
    }
    splits = [make_disjoint_split(real_groups, cells, seed + rep) for rep in range(split_reps)]
    for method in aggregators:
        vectors = pooled_vectors(real_groups, cell_means, cell_counts, method, seed)
        sweep = silhouette_sweep(vectors, seed)
        selected_labels = sweep.pop("labels")
        fixed_labels = kmeans_labels(geometry_coordinates(vectors), family_k, seed)
        retrieval_runs = [
            evaluate_split(split, cell_means, cell_counts, method, seed + rep)
            for rep, split in enumerate(splits)
        ]
        stability_runs = [
            evaluate_split(
                splits[rep], cell_means, cell_counts, method, seed + rep, family_k
            )
            for rep in range(min(geometry_reps, split_reps))
        ]
        stability_runs = [
            {key: record[key] for key in ("ari", "nmi", "purity")}
            for record in stability_runs
        ]
        output["aggregators"][method] = {
            "silhouette_sweep": sweep,
            "silhouette_at_fixed_family_k": silhouette_at_k(vectors, family_k, seed),
            "taxonomy_at_fixed_family_k": random_clustering_test(
                fixed_labels, families, cluster_permutations, seed + 30_001
            ),
            "taxonomy_at_silhouette_selected_k": random_clustering_test(
                selected_labels, families, cluster_permutations, seed + 40_001
            ),
            "split_half_retrieval": {
                "summary": summarize_records(retrieval_runs),
                "runs": retrieval_runs,
                "chance_top1": 1.0 / len(real_groups),
            },
            "split_half_cluster_stability": {
                "summary": summarize_records(stability_runs),
                "runs": stability_runs,
                "k": family_k,
            },
        }
    return output


def null_results(real_groups, cells, families, cell_means, cell_counts,
                 aggregators, null_seeds, geometry_reps, seed):
    family_k, output = len(set(families)), {}
    for scheme_index, scheme in enumerate(NULL_SCHEMES):
        pair_runs = []
        retrieval_runs = {method: [] for method in aggregators}
        stability_runs = {method: [] for method in aggregators}
        silhouette_runs = {method: [] for method in aggregators}
        for null_seed in range(null_seeds):
            run_seed = seed + scheme_index * 1_000_000 + null_seed
            groups = random_partition(
                real_groups, cells, families, scheme, np.random.default_rng(run_seed)
            )
            pair_runs.append(benchmark_pair_auc(groups, cell_means))
            split = make_disjoint_split(groups, cells, run_seed + 100_000)
            for method in aggregators:
                split_result = evaluate_split(
                    split, cell_means, cell_counts, method, run_seed + 200_000
                )
                retrieval_runs[method].append(split_result)
                if null_seed < geometry_reps:
                    stability = evaluate_split(
                        split, cell_means, cell_counts, method,
                        run_seed + 200_000, family_k
                    )
                    stability_runs[method].append({
                        key: stability[key] for key in ("ari", "nmi", "purity")
                    })
                    vectors = pooled_vectors(
                        groups, cell_means, cell_counts, method, run_seed
                    )
                    silhouette_runs[method].append(
                        silhouette_at_k(vectors, family_k, run_seed)
                        ["silhouette_cosine"]
                    )
        output[scheme] = {
            "benchmark_pair_auc": {
                "summary": summarize_records(pair_runs),
                "runs": pair_runs,
            },
            "aggregators": {
                method: {
                    "split_half_retrieval": {
                        "summary": summarize_records(retrieval_runs[method]),
                        "runs": retrieval_runs[method],
                        "chance_top1": 1.0 / len(real_groups),
                    },
                    "split_half_cluster_stability": {
                        "summary": summarize_records(stability_runs[method]),
                        "runs": stability_runs[method],
                        "k": family_k,
                    },
                    "silhouette_at_fixed_family_k": {
                        "summary": scalar_summary(silhouette_runs[method]),
                        "runs": silhouette_runs[method],
                        "k": family_k,
                    },
                }
                for method in aggregators
            },
        }
    return output


def run_matrix(tag, layer, cell_means, cell_counts, cells, real_groups,
               families, capabilities, aggregators, split_reps, null_seeds,
               geometry_reps, cluster_permutations, seed):
    return {
        "schema_version": 2,
        "tag": tag,
        "layer": layer,
        "seed": seed,
        "design": {
            "n_capabilities": len(real_groups),
            "n_capability_benchmark_cells": len(cells),
            "n_unique_datasets": len({cell.dataset_id for cell in cells}),
            "n_represented_families": len(set(families)),
            "capabilities": list(capabilities),
            "families": list(families),
            "real_group_cell_counts": [len(group) for group in real_groups],
            "null_unit": "capability_benchmark_cell",
            "null_constraints": [
                "exact per-group benchmark-cell count",
                "each cell used exactly once",
                "no repeated underlying dataset within a group",
            ],
        },
        "configuration": {
            "aggregators": list(aggregators),
            "split_reps": split_reps,
            "null_seeds": null_seeds,
            "geometry_reps": geometry_reps,
            "cluster_permutations": cluster_permutations,
            "silhouette_grid": K_GRID,
            "taxonomy_k": len(set(families)),
        },
        "real": real_results(
            real_groups, cells, families, cell_means, cell_counts, aggregators,
            split_reps, geometry_reps, cluster_permutations, seed
        ),
        "nulls": null_results(
            real_groups, cells, families, cell_means, cell_counts,
            aggregators, null_seeds, geometry_reps, seed
        ),
    }


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--tag", required=True)
    parser.add_argument("--hidden-dir", required=True)
    parser.add_argument("--delta-hidden-dir")
    parser.add_argument("--data-file", default=str(DATA / "probe_texts.jsonl"))
    parser.add_argument("--layers", nargs="+", type=int, required=True)
    parser.add_argument("--aggregators", nargs="+", choices=AGGREGATORS,
                        default=list(AGGREGATORS))
    parser.add_argument("--split-reps", type=int, default=100)
    parser.add_argument("--null-seeds", type=int, default=100)
    parser.add_argument("--geometry-reps", type=int, default=30)
    parser.add_argument("--cluster-permutations", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--out", default=str(REPO / "artifacts/results/pooling_controls_v2"))
    return parser.parse_args()


def main():
    args = parse_args()
    texts, cells, real_groups, families, capabilities = load_design(args.data_file)
    uid_order = [text_row["uid"] for text_row in texts]
    output_dir = Path(args.out)
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"design: {len(real_groups)} capabilities, {len(cells)} cells, "
        f"{len(set(cell.dataset_id for cell in cells))} datasets, "
        f"{len(set(families))} represented families",
        flush=True,
    )
    for layer in args.layers:
        print(f"[{args.tag}] loading L{layer}", flush=True)
        hidden = load_hidden(
            args.hidden_dir, args.tag, layer, uid_order, args.delta_hidden_dir
        )
        means, counts = cell_statistics(hidden, cells)
        del hidden
        result = run_matrix(
            args.tag, layer, means, counts, cells, real_groups, families, capabilities,
            args.aggregators, args.split_reps, args.null_seeds,
            args.geometry_reps, args.cluster_permutations, args.seed,
        )
        destination = output_dir / f"pooling_controls_v2_{args.tag}_L{layer}.json"
        temporary = destination.with_suffix(".json.tmp")
        temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False))
        temporary.replace(destination)
        real_top1 = result["real"]["aggregators"]["bench_balanced"]["split_half_retrieval"]["summary"]["top1"]["mean"]
        null_top1 = result["nulls"]["random_global"]["aggregators"]["bench_balanced"]["split_half_retrieval"]["summary"]["top1"]["mean"]
        print(
            f"[{args.tag} L{layer}] real/random top1={real_top1:.3f}/{null_top1:.3f} "
            f"-> {destination}",
            flush=True,
        )


if __name__ == "__main__":
    main()
