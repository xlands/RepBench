#!/usr/bin/env python3
"""Paired benchmark-count scaling diagnostic for RepBench.

The candidate set is held fixed to capabilities with at least ``2 * max_m``
distinct benchmark cells.  Within each repeat, one random permutation of six
cells defines nested 1-vs-1, 2-vs-2, and 3-vs-3 splits.  Consequently the only
experimental variable is the number of benchmarks pooled on each side.
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import pooling_controls_v2 as controls


MODELS = {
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


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--hidden-dir",
        default="artifacts/hidden",
    )
    parser.add_argument("--delta-hidden-dir")
    parser.add_argument(
        "--data-file",
        default=str(controls.DATA / "probe_texts.jsonl"),
    )
    parser.add_argument("--reps", type=int, default=300)
    parser.add_argument("--models", nargs="*", choices=sorted(MODELS))
    parser.add_argument("--max-m", type=int, default=3)
    parser.add_argument("--seed", type=int, default=20260808)
    parser.add_argument("--max-tfidf-features", type=int, default=20_000)
    parser.add_argument(
        "--extra-matrix",
        nargs="*",
        default=(),
        metavar="LABEL=PATH",
        help=(
            "additional precomputed dense representations aligned row-for-row "
            "with --data-file, e.g. a sentence encoder or the mean-pooled input "
            "embedding table"
        ),
    )
    parser.add_argument(
        "--out-dir",
        default=str(controls.REPO / "artifacts/results/benchmark_count_scaling"),
    )
    return parser.parse_args()


def make_nested_splits(groups, eligible, max_m, reps, seed):
    """Use the same shuffled cells for every representation and every m."""
    output = []
    for rep in range(reps):
        rng = np.random.default_rng(seed + rep * 1_000_003)
        base = {}
        for group_id in eligible:
            chosen = rng.permutation(np.asarray(groups[group_id], dtype=np.int64))[
                : 2 * max_m
            ]
            if len(chosen) != 2 * max_m:
                raise AssertionError("eligible group is too small")
            base[group_id] = chosen
        output.append({
            m: [
                (base[group_id][:m], base[group_id][max_m:max_m + m])
                for group_id in eligible
            ]
            for m in range(1, max_m + 1)
        })
    return output


def metrics_for_vectors(left, right):
    left = controls.l2_normalize(np.asarray(left, dtype=np.float32))
    right = controls.l2_normalize(np.asarray(right, dtype=np.float32))
    common_mean = np.concatenate([left, right], axis=0).mean(axis=0)
    left = controls.l2_normalize(left - common_mean)
    right = controls.l2_normalize(right - common_mean)
    similarities = left @ right.T
    ranks = 1 + np.sum(similarities > similarities.diagonal()[:, None], axis=1)
    return {
        "top1": float(np.mean(ranks == 1)),
        "top5": float(np.mean(ranks <= 5)),
        "mrr": float(np.mean(1.0 / ranks)),
    }


def evaluate_representation(cell_means, nested_splits, max_m):
    runs = {m: [] for m in range(1, max_m + 1)}
    for split_by_m in nested_splits:
        for m, split in split_by_m.items():
            left = np.stack([cell_means[np.asarray(a)].mean(axis=0) for a, _ in split])
            right = np.stack([cell_means[np.asarray(b)].mean(axis=0) for _, b in split])
            runs[m].append(metrics_for_vectors(left, right))
    curve = {
        str(m): {
            "summary": controls.summarize_records(runs[m]),
            "runs": runs[m],
        }
        for m in range(1, max_m + 1)
    }
    first, last = runs[1], runs[max_m]
    curve["paired_delta_max_minus_1"] = {
        metric: controls.scalar_summary([
            end[metric] - start[metric] for start, end in zip(first, last)
        ])
        for metric in ("top1", "top5", "mrr")
    }
    return curve


def tfidf_cell_means(texts, cells, max_features):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        ngram_range=(1, 2),
        min_df=3,
        max_df=0.995,
        max_features=max_features,
        sublinear_tf=True,
        norm="l2",
        dtype=np.float32,
    )
    matrix = vectorizer.fit_transform([row["text"] for row in texts])
    means = np.vstack([
        np.asarray(matrix[cell.rows].mean(axis=0), dtype=np.float32)
        for cell in cells
    ])
    return means, int(matrix.shape[1])


def write_csv(result, out_dir):
    path = out_dir / "benchmark_count_scaling.csv"
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=[
            "representation", "layer", "benchmarks_per_half", "n_candidates",
            "top1_mean", "top1_q025", "top1_q975",
            "top5_mean", "mrr_mean", "mrr_q025", "mrr_q975",
        ])
        writer.writeheader()
        for name, record in result["representations"].items():
            for m in range(1, result["configuration"]["max_m"] + 1):
                summary = record["curve"][str(m)]["summary"]
                writer.writerow({
                    "representation": name,
                    "layer": record["layer"],
                    "benchmarks_per_half": m,
                    "n_candidates": result["design"]["n_eligible_capabilities"],
                    "top1_mean": summary["top1"]["mean"],
                    "top1_q025": summary["top1"]["q025"],
                    "top1_q975": summary["top1"]["q975"],
                    "top5_mean": summary["top5"]["mean"],
                    "mrr_mean": summary["mrr"]["mean"],
                    "mrr_q025": summary["mrr"]["q025"],
                    "mrr_q975": summary["mrr"]["q975"],
                })
    return path


def is_hidden(name, record):
    """True for probed-model activations, False for input-only representations.

    Older result files predate the explicit ``kind`` tag and carry exactly one
    input-only row, so fall back to its name.
    """
    return record.get("kind", "hidden" if name != "tfidf_word12" else "input") == "hidden"


def hidden_macro(result, metric, m):
    values = [
        record["curve"][str(m)]["summary"][metric]["mean"]
        for name, record in result["representations"].items()
        if is_hidden(name, record)
    ]
    return float(np.mean(values))


def write_markdown(result, out_dir):
    n = result["design"]["n_eligible_capabilities"]
    max_m = result["configuration"]["max_m"]
    rows = [
        "# Benchmark-count scaling diagnostic",
        "",
        f"Fixed candidate set: {n} capabilities with at least {2 * max_m} distinct "
        "benchmark cells. Splits are paired and nested; only the number of benchmarks "
        "per half changes.",
        "",
        "| Representation | Layer | top-1 1v1 | top-1 2v2 | top-1 3v3 | Δ 3v3−1v1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    deltas = []
    for name, record in result["representations"].items():
        values = [record["curve"][str(m)]["summary"]["top1"]["mean"]
                  for m in range(1, max_m + 1)]
        delta = record["curve"]["paired_delta_max_minus_1"]["top1"]["mean"]
        if is_hidden(name, record):
            deltas.append(delta)
        rows.append(
            f"| {name} | {record['layer']} | "
            + " | ".join(f"{value:.3f}" for value in values)
            + f" | {delta:+.3f} |"
        )
    macro = [hidden_macro(result, "top1", m) for m in range(1, max_m + 1)]
    rows.extend([
        "",
        "## Macro result",
        "",
        f"- Hidden-state mean top-1: "
        + " -> ".join(f"{value:.3f}" for value in macro) + ".",
        f"- Mean hidden-state 3v3−1v1 change: {np.mean(deltas):+.3f}; "
        f"models improving: {sum(delta > 0 for delta in deltas)}/{len(deltas)}.",
        f"- Chance top-1 for the fixed candidate set: {1 / n:.4f}.",
        "- This is a conditional scaling diagnostic on the well-supported subset, "
        "not a replacement for the 94-way formal result.",
        "",
        "Eligible capabilities:",
        "",
        ", ".join(result["design"]["eligible_capabilities"]),
        "",
    ])
    path = out_dir / "RESULTS.md"
    path.write_text("\n".join(rows))
    return path


def make_plot(result, out_dir):
    max_m = result["configuration"]["max_m"]
    xs = np.arange(1, max_m + 1)
    input_styles = {
        "tfidf_word12": ("#E6550D", "s", "TF-IDF input"),
        "tfidf_z": ("#A63603", "D", "TF-IDF (z-scored)"),
        "inputemb": ("#31A354", "^", "input embeddings"),
        "stemb": ("#756BB1", "v", "sentence encoder"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))
    for ax, metric, ylabel in zip(
        axes, ("top1", "mrr"), ("16-way top-1", "Mean reciprocal rank")
    ):
        for name, record in result["representations"].items():
            if not is_hidden(name, record):
                continue
            ys = [record["curve"][str(m)]["summary"][metric]["mean"] for m in xs]
            ax.plot(xs, ys, color="#9ECAE1", alpha=0.65, linewidth=1)
        macro = [hidden_macro(result, metric, int(m)) for m in xs]
        ax.plot(xs, macro, color="#08519C", marker="o", linewidth=2.5,
                label="12-model hidden mean")
        for name, record in result["representations"].items():
            if is_hidden(name, record):
                continue
            color, marker, label = input_styles.get(
                name, ("#E6550D", "s", name)
            )
            ys = [record["curve"][str(m)]["summary"][metric]["mean"] for m in xs]
            ax.plot(xs, ys, color=color, marker=marker, linestyle="--",
                    linewidth=2, label=label)
        if metric == "top1":
            ax.axhline(1 / result["design"]["n_eligible_capabilities"],
                       color="#555555", linestyle=":", label="chance")
        ax.set_xticks(xs)
        ax.set_xlabel("Distinct benchmark cells per half")
        ax.set_ylabel(ylabel)
        ax.grid(alpha=0.2)
        ax.legend(fontsize=8)
    fig.suptitle("RepBench benchmark-count scaling (fixed 16-capability set)")
    fig.tight_layout()
    for suffix in ("png", "svg", "pdf"):
        kwargs = {"dpi": 180} if suffix == "png" else {}
        fig.savefig(out_dir / f"benchmark_count_scaling.{suffix}",
                    bbox_inches="tight", **kwargs)
    plt.close(fig)


def main():
    args = parse_args()
    if args.max_m != 3:
        raise ValueError("the current report layout expects --max-m 3")
    texts, cells, groups, families, capabilities = controls.load_design(
        args.data_file
    )
    eligible = [i for i, group in enumerate(groups) if len(group) >= 2 * args.max_m]
    if len(eligible) < 2:
        raise RuntimeError("too few eligible capabilities")
    nested = make_nested_splits(
        groups, eligible, args.max_m, args.reps, args.seed
    )
    result = {
        "schema_version": "benchmark-count-scaling-v1",
        "configuration": {
            "reps": args.reps,
            "max_m": args.max_m,
            "seed": args.seed,
            "pooling": "benchmark_balanced_mean",
            "retrieval": "centered_cosine_left_to_right",
            "paired_nested_splits": True,
        },
        "design": {
            "n_all_capabilities": len(groups),
            "n_eligible_capabilities": len(eligible),
            "chance_top1": 1 / len(eligible),
            "eligible_capabilities": [capabilities[i] for i in eligible],
            "eligible_benchmark_counts": {
                capabilities[i]: len(groups[i]) for i in eligible
            },
        },
        "representations": {},
    }
    uid_order = [row["uid"] for row in texts]
    selected_models = args.models or list(MODELS)
    for tag in selected_models:
        layer = MODELS[tag]
        print(f"[{tag} L{layer}] loading", flush=True)
        hidden = controls.load_hidden(
            args.hidden_dir, tag, layer, uid_order, args.delta_hidden_dir
        )
        means, _ = controls.cell_statistics(hidden, cells)
        del hidden
        curve = evaluate_representation(means, nested, args.max_m)
        result["representations"][tag] = {
            "kind": "hidden", "layer": layer, "curve": curve
        }
        values = [curve[str(m)]["summary"]["top1"]["mean"]
                  for m in range(1, args.max_m + 1)]
        print("  top1 " + " -> ".join(f"{value:.3f}" for value in values), flush=True)

    print("[TF-IDF] fitting input-only features", flush=True)
    tfidf_means, n_features = tfidf_cell_means(
        texts, cells, args.max_tfidf_features
    )
    curve = evaluate_representation(tfidf_means, nested, args.max_m)
    result["representations"]["tfidf_word12"] = {
        "kind": "input",
        "layer": "input",
        "n_features": n_features,
        "curve": curve,
    }

    for spec in args.extra_matrix:
        label, _, path = spec.partition("=")
        print(f"[{label}] loading {path}", flush=True)
        matrix = np.load(path).astype(np.float32)
        if len(matrix) != len(texts):
            raise ValueError(
                f"{path} has {len(matrix)} rows, --data-file has {len(texts)}"
            )
        means, _ = controls.cell_statistics(matrix, cells)
        del matrix
        curve = evaluate_representation(means, nested, args.max_m)
        result["representations"][label] = {
            "kind": "input", "layer": "input", "curve": curve
        }
        values = [curve[str(m)]["summary"]["top1"]["mean"]
                  for m in range(1, args.max_m + 1)]
        print("  top1 " + " -> ".join(f"{value:.3f}" for value in values), flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    destination = out_dir / "benchmark_count_scaling.json"
    temporary = destination.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(result, indent=2, ensure_ascii=False))
    temporary.replace(destination)
    write_csv(result, out_dir)
    write_markdown(result, out_dir)
    make_plot(result, out_dir)
    print(f"wrote scaling diagnostic to {out_dir}", flush=True)


if __name__ == "__main__":
    main()
