#!/usr/bin/env python3
"""Summarize RepBench v2 controls into CSV, Markdown, SVG, and PDF."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BEST_LAYERS = {
    "qwen3-0.6b": 28,
    "qwen3-1.7b": 21,
    "qwen3-4b": 18,
    "qwen3-8b": 36,
    "qwen3-32b": 64,
    "qwen3.5-9b": 32,
    "llama3.1-8b": 32,
    "gemma2-9b": 42,
    "gemma4-12b": 36,
    "gemma4-31b": 30,
    "deepseek-r1-8b": 18,
    "deepseek-v4-flash": 22,
}
ORDER = list(BEST_LAYERS)
DISPLAY = {
    "qwen3-0.6b": "Qwen3-0.6B",
    "qwen3-1.7b": "Qwen3-1.7B",
    "qwen3-4b": "Qwen3-4B",
    "qwen3-8b": "Qwen3-8B",
    "qwen3-32b": "Qwen3-32B",
    "qwen3.5-9b": "Qwen3.5-9B",
    "llama3.1-8b": "Llama-3.1-8B",
    "gemma2-9b": "Gemma-2-9B",
    "gemma4-12b": "Gemma-4-12B",
    "gemma4-31b": "Gemma-4-31B",
    "deepseek-r1-8b": "R1-Distill-8B",
    "deepseek-v4-flash": "DSv4-Flash",
}
AGGS = ["bench_balanced", "flat_mean", "geometric_median", "single_bench"]
AGG_DISPLAY = {
    "bench_balanced": "benchmark-balanced",
    "flat_mean": "flat text mean",
    "geometric_median": "geometric median",
    "single_bench": "single benchmark",
}
DEPTHS = {
    "qwen3-8b": [9, 18, 27, 36],
    "llama3.1-8b": [8, 16, 24, 32],
    "gemma2-9b": [10, 21, 32, 42],
}


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--results-dir",
        default="artifacts/results/pooling_controls_v2",
    )
    parser.add_argument(
        "--out-dir",
        default="artifacts/results/pooling_controls_v2/summary",
    )
    return parser.parse_args()


def load_results(results_dir):
    records = {}
    for path in sorted(Path(results_dir).glob("pooling_controls_v2_*.json")):
        record = json.loads(path.read_text())
        records[(record["tag"], str(record["layer"]))] = record
    return records


def mean(values):
    return float(np.mean(values))


def get_best(records, tag):
    return records[(tag, str(BEST_LAYERS[tag]))]


def agg_metrics(record, method):
    real = record["real"]["aggregators"][method]
    global_null = record["nulls"]["random_global"]["aggregators"][method]
    family_null = record["nulls"]["random_within_family"]["aggregators"][method]
    fixed = real["taxonomy_at_fixed_family_k"]["metrics"]
    selected = real["taxonomy_at_silhouette_selected_k"]["metrics"]
    return {
        "real_top1": real["split_half_retrieval"]["summary"]["top1"]["mean"],
        "real_top1_lo": real["split_half_retrieval"]["summary"]["top1"]["q025"],
        "real_top1_hi": real["split_half_retrieval"]["summary"]["top1"]["q975"],
        "global_top1": global_null["split_half_retrieval"]["summary"]["top1"]["mean"],
        "global_top1_lo": global_null["split_half_retrieval"]["summary"]["top1"]["q025"],
        "global_top1_hi": global_null["split_half_retrieval"]["summary"]["top1"]["q975"],
        "family_top1": family_null["split_half_retrieval"]["summary"]["top1"]["mean"],
        "real_stability_ari": real["split_half_cluster_stability"]["summary"]["ari"]["mean"],
        "global_stability_ari": global_null["split_half_cluster_stability"]["summary"]["ari"]["mean"],
        "family_stability_ari": family_null["split_half_cluster_stability"]["summary"]["ari"]["mean"],
        "real_fixed_silhouette": real["silhouette_at_fixed_family_k"]["silhouette_cosine"],
        "global_fixed_silhouette": global_null["silhouette_at_fixed_family_k"]["summary"]["mean"],
        "family_fixed_silhouette": family_null["silhouette_at_fixed_family_k"]["summary"]["mean"],
        "best_k": real["silhouette_sweep"]["best_k"],
        "best_silhouette": real["silhouette_sweep"]["best_silhouette"],
        "fixed_ari": fixed["ari"]["observed"],
        "fixed_ari_null": fixed["ari"]["null"]["mean"],
        "fixed_ari_p": fixed["ari"]["p_one_sided"],
        "fixed_nmi": fixed["nmi"]["observed"],
        "fixed_nmi_null": fixed["nmi"]["null"]["mean"],
        "fixed_nmi_p": fixed["nmi"]["p_one_sided"],
        "fixed_purity": fixed["purity"]["observed"],
        "fixed_purity_null": fixed["purity"]["null"]["mean"],
        "fixed_purity_p": fixed["purity"]["p_one_sided"],
        "selected_ari": selected["ari"]["observed"],
        "selected_nmi": selected["nmi"]["observed"],
        "selected_purity": selected["purity"]["observed"],
    }


def pair_metrics(record):
    return {
        "real_pair_auc": record["real"]["benchmark_pair_auc"]["auc"],
        "global_pair_auc": record["nulls"]["random_global"]["benchmark_pair_auc"]["summary"]["auc"]["mean"],
        "family_pair_auc": record["nulls"]["random_within_family"]["benchmark_pair_auc"]["summary"]["auc"]["mean"],
    }


def write_best_csv(records, out_dir):
    rows = []
    for tag in ORDER:
        record = get_best(records, tag)
        row = {
            "tag": tag,
            "model": DISPLAY[tag],
            "layer": BEST_LAYERS[tag],
            **pair_metrics(record),
            **agg_metrics(record, "bench_balanced"),
        }
        rows.append(row)
    path = out_dir / "best_layer_primary_metrics.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_agg_csv(records, out_dir):
    rows = []
    for method in AGGS:
        per_model = [agg_metrics(get_best(records, tag), method) for tag in ORDER]
        rows.append({
            "aggregator": method,
            "display": AGG_DISPLAY[method],
            **{
                key: mean([row[key] for row in per_model])
                for key in (
                    "real_top1", "global_top1", "family_top1",
                    "real_stability_ari", "global_stability_ari",
                    "real_fixed_silhouette", "global_fixed_silhouette",
                    "fixed_ari", "fixed_ari_null", "fixed_nmi",
                    "fixed_nmi_null", "fixed_purity", "fixed_purity_null",
                )
            },
        })
    path = out_dir / "aggregator_sensitivity.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def write_depth_csv(records, out_dir):
    rows = []
    for tag, layers in DEPTHS.items():
        for fraction, layer in zip((0.25, 0.50, 0.75, 1.00), layers):
            record = records[(tag, str(layer))]
            rows.append({
                "tag": tag,
                "model": DISPLAY[tag],
                "fractional_depth": fraction,
                "layer": layer,
                **pair_metrics(record),
                **agg_metrics(record, "bench_balanced"),
            })
    path = out_dir / "depth_robustness.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    return rows


def fmt(value):
    return f"{value:.3f}"


def write_markdown(records, best_rows, agg_rows, depth_rows, out_dir):
    tfidf_record = records[("tfidf_word12", "input")]
    tfidf = {**pair_metrics(tfidf_record), **agg_metrics(tfidf_record, "bench_balanced")}
    hidden_top1 = [row["real_top1"] for row in best_rows]
    hidden_auc = [row["real_pair_auc"] for row in best_rows]
    sig = {
        metric: sum(row[f"fixed_{metric}_p"] <= 0.01 for row in best_rows)
        for metric in ("ari", "nmi", "purity")
    }
    lines = [
        "# RepBench pooling controls v2 — formal results",
        "",
        "Generated from the complete seed-level JSON files. The paper sources were not modified.",
        "",
        "## Experimental coverage",
        "",
        "- 12 model checkpoints at their predeclared best Diff-mean layer.",
        "- 100 real disjoint-benchmark splits and 100 matched null partitions per best-layer cell.",
        "- 30 geometry/stability repeats and 2,000 size-matched random-clustering permutations.",
        "- Four aggregators plus a 20k-feature word TF-IDF input-only baseline.",
        "- Four-layer depth robustness for Qwen3-8B, Llama-3.1-8B, and Gemma-2-9B.",
        "",
        "## Primary benchmark-balanced results",
        "",
        "| Model | L | top-1 real | global random | within-family | pair AUC real/random | fixed-k ARI (null, p) | NMI (null, p) | purity (null, p) |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for row in best_rows:
        lines.append(
            f"| {row['model']} | {row['layer']} | {fmt(row['real_top1'])} | "
            f"{fmt(row['global_top1'])} | {fmt(row['family_top1'])} | "
            f"{fmt(row['real_pair_auc'])}/{fmt(row['global_pair_auc'])} | "
            f"{fmt(row['fixed_ari'])} ({fmt(row['fixed_ari_null'])}, {row['fixed_ari_p']:.4f}) | "
            f"{fmt(row['fixed_nmi'])} ({fmt(row['fixed_nmi_null'])}, {row['fixed_nmi_p']:.4f}) | "
            f"{fmt(row['fixed_purity'])} ({fmt(row['fixed_purity_null'])}, {row['fixed_purity_p']:.4f}) |"
        )
    lines += [
        "",
        "## Aggregator sensitivity (mean over 12 best-layer models)",
        "",
        "| Aggregator | top-1 real | global random | within-family | stability ARI real/random | fixed-k silhouette real/random |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for row in agg_rows:
        lines.append(
            f"| {row['display']} | {fmt(row['real_top1'])} | {fmt(row['global_top1'])} | "
            f"{fmt(row['family_top1'])} | {fmt(row['real_stability_ari'])}/"
            f"{fmt(row['global_stability_ari'])} | {fmt(row['real_fixed_silhouette'])}/"
            f"{fmt(row['global_fixed_silhouette'])} |"
        )
    lines += [
        "",
        "## Input-only diagnostic",
        "",
        f"- Hidden-state best-layer mean: top-1 {mean(hidden_top1):.3f}; pair AUC {mean(hidden_auc):.3f}.",
        f"- Word TF-IDF: top-1 {tfidf['real_top1']:.3f}; pair AUC {tfidf['real_pair_auc']:.3f}.",
        "- Therefore the controls validate cross-benchmark semantic coherence, but do not isolate model-internal capacity from input semantics.",
        "",
        "## Audit conclusions",
        "",
        f"- Fixed-k taxonomy agreement beats matched random clustering at p<=0.01 on "
        f"{sig['ari']}/12 models for ARI, {sig['nmi']}/12 for NMI, and "
        f"{sig['purity']}/12 for purity.",
        "- Global random pooling remains at chance for retrieval, while the within-family null is intermediate.",
        "- Silhouette remains non-decisive: random pooling also has positive fixed-k silhouette, so it is descriptive rather than validating evidence.",
        "- Single-benchmark is an ablation, not a pooling estimator; its weaker retrieval quantifies the benefit of cross-benchmark aggregation.",
        "",
        "## Depth robustness",
        "",
        "| Model | depth | layer | top-1 real/random | pair AUC real/random |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in depth_rows:
        lines.append(
            f"| {row['model']} | {row['fractional_depth']:.2f} | {row['layer']} | "
            f"{fmt(row['real_top1'])}/{fmt(row['global_top1'])} | "
            f"{fmt(row['real_pair_auc'])}/{fmt(row['global_pair_auc'])} |"
        )
    (out_dir / "RESULTS.md").write_text("\n".join(lines) + "\n")


def make_figure(records, best_rows, agg_rows, depth_rows, out_dir):
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5))

    ax = axes[0, 0]
    y = np.arange(len(best_rows))
    real = np.asarray([row["real_top1"] for row in best_rows])
    random = np.asarray([row["global_top1"] for row in best_rows])
    ax.hlines(y, random, real, color="#B8C2CC", linewidth=1.5)
    ax.scatter(real, y, color="#1B9E77", label="RepBench grouping", zorder=3)
    ax.scatter(random, y, color="#D95F02", label="global random", zorder=3)
    ax.axvline(1 / 94, color="#555555", linestyle="--", linewidth=1, label="chance")
    ax.set_yticks(y, [row["model"] for row in best_rows])
    ax.invert_yaxis()
    ax.set_xlabel("Disjoint-benchmark top-1")
    ax.set_title("A. Matched random pooling, 12 models")
    ax.legend(fontsize=8, loc="lower right")

    ax = axes[0, 1]
    x = np.arange(len(agg_rows))
    width = 0.36
    ax.bar(x - width / 2, [row["real_top1"] for row in agg_rows],
           width, color="#1B9E77", label="real")
    ax.bar(x + width / 2, [row["global_top1"] for row in agg_rows],
           width, color="#D95F02", label="global random")
    ax.axhline(1 / 94, color="#555555", linestyle="--", linewidth=1)
    ax.set_xticks(x, [row["display"] for row in agg_rows], rotation=18, ha="right")
    ax.set_ylabel("Mean top-1 over 12 models")
    ax.set_title("B. Aggregator sensitivity")
    ax.legend(fontsize=8)

    ax = axes[1, 0]
    metric_names = ["ARI", "NMI", "Purity"]
    observed = [
        mean([row["fixed_ari"] for row in best_rows]),
        mean([row["fixed_nmi"] for row in best_rows]),
        mean([row["fixed_purity"] for row in best_rows]),
    ]
    null = [
        mean([row["fixed_ari_null"] for row in best_rows]),
        mean([row["fixed_nmi_null"] for row in best_rows]),
        mean([row["fixed_purity_null"] for row in best_rows]),
    ]
    x = np.arange(3)
    ax.bar(x - width / 2, observed, width, color="#7570B3", label="KMeans")
    ax.bar(x + width / 2, null, width, color="#BDBDBD", label="size-matched random")
    ax.set_xticks(x, metric_names)
    ax.set_ylabel("Mean agreement at k=11")
    ax.set_title("C. Taxonomy agreement vs random clustering")
    ax.legend(fontsize=8)

    ax = axes[1, 1]
    for tag, color in zip(DEPTHS, ("#1B9E77", "#377EB8", "#984EA3")):
        rows = [row for row in depth_rows if row["tag"] == tag]
        ax.plot(
            [row["fractional_depth"] for row in rows],
            [row["real_top1"] for row in rows],
            marker="o",
            color=color,
            label=DISPLAY[tag],
        )
    tfidf = agg_metrics(records[("tfidf_word12", "input")], "bench_balanced")
    ax.axhline(tfidf["real_top1"], color="#E6AB02", linestyle=":", label="TF-IDF")
    ax.axhline(1 / 94, color="#555555", linestyle="--", linewidth=1, label="chance")
    ax.set_xticks([0.25, 0.50, 0.75, 1.00])
    ax.set_xlabel("Fractional depth")
    ax.set_ylabel("Disjoint-benchmark top-1")
    ax.set_title("D. Depth robustness and input baseline")
    ax.legend(fontsize=8, ncol=2)

    fig.tight_layout()
    fig.savefig(out_dir / "pooling_controls_v2.png", dpi=180, bbox_inches="tight")
    fig.savefig(out_dir / "pooling_controls_v2.svg", bbox_inches="tight")
    fig.savefig(out_dir / "pooling_controls_v2.pdf", bbox_inches="tight")
    plt.close(fig)


def main():
    args = parse_args()
    records = load_results(args.results_dir)
    expected = {(tag, str(layer)) for tag, layer in BEST_LAYERS.items()}
    expected |= {
        (tag, str(layer)) for tag, layers in DEPTHS.items() for layer in layers
    }
    expected.add(("tfidf_word12", "input"))
    missing = sorted(expected - set(records))
    if missing:
        raise RuntimeError(f"missing formal results: {missing}")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    best_rows = write_best_csv(records, out_dir)
    agg_rows = write_agg_csv(records, out_dir)
    depth_rows = write_depth_csv(records, out_dir)
    write_markdown(records, best_rows, agg_rows, depth_rows, out_dir)
    make_figure(records, best_rows, agg_rows, depth_rows, out_dir)
    print(f"wrote formal summaries to {out_dir}")


if __name__ == "__main__":
    main()
