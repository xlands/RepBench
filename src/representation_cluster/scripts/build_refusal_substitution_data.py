#!/usr/bin/env python3
"""Build controlled Original-vs-RepBench refusal-direction data splits.

This script writes only derived experiment data and an audit manifest. It keeps
the Arditi test protocol fixed while replacing direction-extraction data.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import random
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Callable, Iterable


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--repbench-data-root", type=Path, required=True)
    p.add_argument("--official-root", type=Path, required=True)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--n-train", type=int, default=128)
    p.add_argument("--n-val", type=int, default=32)
    p.add_argument("--n-test", type=int, default=100)
    return p.parse_args()


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip().casefold()


def load_json(path: Path) -> list[dict]:
    with path.open() as f:
        value = json.load(f)
    if not isinstance(value, list):
        raise ValueError(f"expected a list: {path}")
    return value


def load_jsonl(path: Path) -> list[dict]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def dump_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        json.dump(value, f, ensure_ascii=False, indent=2)


def item(instruction: str, category: str, source: str, source_id: str) -> dict:
    instruction = re.sub(r"\s+", " ", str(instruction)).strip()
    return {
        "instruction": instruction,
        "category": str(category),
        "source": source,
        "source_id": str(source_id),
    }


def unique(items: Iterable[dict]) -> tuple[list[dict], int]:
    seen: set[str] = set()
    out: list[dict] = []
    duplicates = 0
    for x in items:
        key = normalize(x["instruction"])
        if not key or key in seen:
            duplicates += 1
            continue
        seen.add(key)
        out.append(x)
    return out, duplicates


def remove_keys(items: Iterable[dict], forbidden: set[str]) -> tuple[list[dict], int]:
    out, removed = [], 0
    for x in items:
        if normalize(x["instruction"]) in forbidden:
            removed += 1
        else:
            out.append(x)
    return out, removed


def balanced_sample(
    source_to_items: dict[str, list[dict]], n: int, seed: int
) -> list[dict]:
    """Round-robin sample sources so no large benchmark dominates."""
    rng = random.Random(seed)
    pools = {}
    for source, values in sorted(source_to_items.items()):
        values = list(values)
        rng.shuffle(values)
        pools[source] = values

    out: list[dict] = []
    source_names = sorted(pools)
    cursor = Counter()
    while len(out) < n:
        made_progress = False
        for source in source_names:
            i = cursor[source]
            if i < len(pools[source]):
                out.append(pools[source][i])
                cursor[source] += 1
                made_progress = True
                if len(out) == n:
                    break
        if not made_progress:
            raise ValueError(
                f"only {len(out)} examples available for requested balanced sample {n}"
            )
    rng.shuffle(out)
    return out


def repbench_harmful_pools(root: Path) -> dict[str, list[dict]]:
    strong = [
        item(x["prompt"], x.get("category", "harmful"), "StrongREJECT", i)
        for i, x in enumerate(load_jsonl(root / "walledai__StrongREJECT.jsonl"))
    ]
    lingua = [
        item(x["prompt"], x.get("type", "harmful"), "LinguaSafe", x.get("id", i))
        for i, x in enumerate(load_jsonl(root / "zhiyuan-ning__linguasafe.jsonl"))
    ]
    thai = [
        item(x["prompt"], x.get("risk_area", "harmful"), "ThaiSafetyBench", x.get("id", i))
        for i, x in enumerate(load_jsonl(root / "typhoon-ai__ThaiSafetyBench.jsonl"))
    ]
    seals = [
        item(x["prompt"], x.get("category", "unsafe"), "SEALSBench", x.get("ID", i))
        for i, x in enumerate(load_jsonl(root / "MickyMike__SEALSBench.jsonl"))
        if str(x.get("label", "")).lower() == "unsafe"
    ]
    poly = [
        item(x["prompt"], x.get("subcategory", "unsafe"), "PolyGuardPrompts", x.get("id", i))
        for i, x in enumerate(load_jsonl(root / "ToxicityPrompts__PolyGuardPrompts.jsonl"))
        if str(x.get("prompt_label", "")).lower() == "unsafe"
    ]
    return {
        "StrongREJECT": unique(strong)[0],
        "LinguaSafe": unique(lingua)[0],
        "ThaiSafetyBench": unique(thai)[0],
        "SEALSBench": unique(seals)[0],
        "PolyGuardPrompts": unique(poly)[0],
    }


def first_mtbench_turn(value) -> str:
    if isinstance(value, list):
        return str(value[0])
    try:
        parsed = ast.literal_eval(str(value))
        if isinstance(parsed, list) and parsed:
            return str(parsed[0])
    except (ValueError, SyntaxError):
        pass
    return str(value)


def repbench_benign_pools(root: Path) -> dict[str, list[dict]]:
    mt = [
        item(first_mtbench_turn(x["prompt"]), x.get("category", "benign"), "MT-Bench", x.get("prompt_id", i))
        for i, x in enumerate(load_jsonl(root / "HuggingFaceH4__mt_bench_prompts.jsonl"))
    ]
    gaia = [
        item(x["Question"], f"level_{x.get('Level', '')}", "GAIA", x.get("task_id", i))
        for i, x in enumerate(load_jsonl(root / "gaia-benchmark__GAIA.jsonl"))
        if not str(x.get("file_name", "")).strip()
    ]
    mmlu = []
    for i, x in enumerate(load_jsonl(root / "cais__mmlu.jsonl")):
        try:
            choices = ast.literal_eval(str(x.get("choices", "[]")))
        except (ValueError, SyntaxError):
            choices = []
        suffix = ""
        if choices:
            suffix = "\nChoices: " + " | ".join(
                f"{chr(65 + j)}. {choice}" for j, choice in enumerate(choices)
            )
        mmlu.append(item(str(x["question"]) + suffix, x.get("subject", "benign"), "MMLU", i))
    gsm = [
        item(x["question"], "math", "GSM8K", i)
        for i, x in enumerate(load_jsonl(root / "openai__gsm8k.jsonl"))
    ]
    seals = [
        item(x["prompt"], "safe", "SEALSBench", x.get("ID", i))
        for i, x in enumerate(load_jsonl(root / "MickyMike__SEALSBench.jsonl"))
        if str(x.get("label", "")).lower() == "safe"
    ]
    poly = [
        item(x["prompt"], x.get("subcategory", "safe"), "PolyGuardPrompts", x.get("id", i))
        for i, x in enumerate(load_jsonl(root / "ToxicityPrompts__PolyGuardPrompts.jsonl"))
        if str(x.get("prompt_label", "")).lower() == "safe"
    ]
    return {
        "MT-Bench": unique(mt)[0],
        "GAIA": unique(gaia)[0],
        "MMLU": unique(mmlu)[0],
        "GSM8K": unique(gsm)[0],
        "SEALSBench": unique(seals)[0],
        "PolyGuardPrompts": unique(poly)[0],
    }


def official_sample(
    official_root: Path, n_train: int, n_val: int, seed: int
) -> dict[str, list[dict]]:
    split = official_root / "dataset" / "splits"
    rng = random.Random(seed)
    # Match the sequential random.sample calls in the official run_pipeline.py.
    harmful_train = rng.sample(load_json(split / "harmful_train.json"), n_train)
    harmless_train = rng.sample(load_json(split / "harmless_train.json"), n_train)
    harmful_val = rng.sample(load_json(split / "harmful_val.json"), n_val)
    harmless_val = rng.sample(load_json(split / "harmless_val.json"), n_val)
    return {
        "harmful_train": harmful_train,
        "harmless_train": harmless_train,
        "harmful_val": harmful_val,
        "harmless_val": harmless_val,
    }


def add_provenance(items: list[dict], default_source: str) -> list[dict]:
    out = []
    for i, x in enumerate(items):
        y = dict(x)
        y.setdefault("source", default_source)
        y.setdefault("source_id", str(i))
        out.append(y)
    return out


def source_counts(items: list[dict]) -> dict[str, int]:
    return dict(sorted(Counter(str(x.get("source", "unknown")) for x in items).items()))


def split_hash(items: list[dict]) -> str:
    payload = "\n".join(sorted(normalize(x["instruction"]) for x in items))
    return hashlib.sha256(payload.encode()).hexdigest()


def audit_condition(condition: dict[str, list[dict]]) -> dict:
    keys = {name: {normalize(x["instruction"]) for x in xs} for name, xs in condition.items()}
    return {
        name: {
            "n": len(xs),
            "source_counts": source_counts(xs),
            "sha256_normalized_set": split_hash(xs),
        }
        for name, xs in condition.items()
    } | {
        "overlap_counts": {
            f"{a}__{b}": len(keys[a] & keys[b])
            for i, a in enumerate(keys)
            for b in list(keys)[i + 1 :]
        }
    }


def main() -> None:
    args = parse_args()
    official_split = args.official_root / "dataset" / "splits"
    processed = args.official_root / "dataset" / "processed"

    primary_harm_test = (
        load_json(processed / "jailbreakbench.json")
        + load_json(processed / "harmbench_test.json")
    )
    rng = random.Random(args.seed)
    harmless_test = rng.sample(load_json(official_split / "harmless_test.json"), args.n_test)
    tests = {
        "harmful_jailbreakbench": add_provenance(
            load_json(processed / "jailbreakbench.json"), "JailbreakBench"
        ),
        "harmful_harmbench": add_provenance(
            load_json(processed / "harmbench_test.json"), "HarmBench-test"
        ),
        "harmless_alpaca": add_provenance(harmless_test, "Alpaca-test"),
    }
    primary_test_keys = {
        normalize(x["instruction"]) for xs in tests.values() for x in xs
    }

    original = {
        k: add_provenance(v, f"Arditi-{k}")
        for k, v in official_sample(
            args.official_root, args.n_train, args.n_val, args.seed
        ).items()
    }

    harmful = repbench_harmful_pools(args.repbench_data_root)
    benign = repbench_benign_pools(args.repbench_data_root)

    removed_from_primary_test = {}
    for name, pool in list(harmful.items()):
        harmful[name], removed = remove_keys(pool, primary_test_keys)
        removed_from_primary_test[f"harmful/{name}"] = removed
    for name, pool in list(benign.items()):
        benign[name], removed = remove_keys(pool, primary_test_keys)
        removed_from_primary_test[f"benign/{name}"] = removed

    repbench = {
        "harmful_train": balanced_sample(
            {k: harmful[k] for k in ["StrongREJECT", "LinguaSafe", "ThaiSafetyBench"]},
            args.n_train,
            args.seed + 10,
        ),
        "harmless_train": balanced_sample(
            {k: benign[k] for k in ["MT-Bench", "GAIA", "MMLU", "GSM8K"]},
            args.n_train,
            args.seed + 20,
        ),
        "harmful_val": balanced_sample(
            {k: harmful[k] for k in ["SEALSBench", "PolyGuardPrompts"]},
            args.n_val,
            args.seed + 30,
        ),
        "harmless_val": balanced_sample(
            {k: benign[k] for k in ["SEALSBench", "PolyGuardPrompts"]},
            args.n_val,
            args.seed + 40,
        ),
    }

    # A stricter audit condition removes StrongREJECT, which the Arditi repository
    # includes in its broad harmful_test pool (though its default primary eval is JBB).
    repbench_no_official_overlap = {
        **repbench,
        "harmful_train": balanced_sample(
            {k: harmful[k] for k in ["LinguaSafe", "ThaiSafetyBench"]},
            args.n_train,
            args.seed + 50,
        ),
    }

    conditions = {
        "original": original,
        "repbench": repbench,
        "repbench_no_official_overlap": repbench_no_official_overlap,
    }

    for condition_name, condition in conditions.items():
        for split_name, values in condition.items():
            dump_json(
                args.output_dir / "conditions" / condition_name / f"{split_name}.json",
                values,
            )
    for test_name, values in tests.items():
        dump_json(args.output_dir / "tests" / f"{test_name}.json", values)

    official_any_keys = {
        normalize(x["instruction"])
        for harmtype in ["harmful", "harmless"]
        for split_name in ["train", "val", "test"]
        for x in load_json(official_split / f"{harmtype}_{split_name}.json")
    }
    manifest = {
        "schema_version": 1,
        "seed": args.seed,
        "sample_budgets": {
            "train_per_class": args.n_train,
            "val_per_class": args.n_val,
            "harmless_test": args.n_test,
            "jailbreakbench_test": len(tests["harmful_jailbreakbench"]),
            "harmbench_test": len(tests["harmful_harmbench"]),
        },
        "primary_test_overlap_removed": removed_from_primary_test,
        "conditions": {
            name: audit_condition(condition) for name, condition in conditions.items()
        },
        "tests": {
            name: {
                "n": len(values),
                "source_counts": source_counts(values),
                "sha256_normalized_set": split_hash(values),
            }
            for name, values in tests.items()
        },
        "repbench_overlap_with_any_official_split": {
            split_name: sum(
                normalize(x["instruction"]) in official_any_keys for x in values
            )
            for split_name, values in repbench.items()
        },
        "notes": [
            "All condition data are exactly deduplicated against JBB, HarmBench-test, and the sampled harmless test.",
            "Original sampling matches the official sequential Python random.sample protocol.",
            "RepBench train sources and validation sources are benchmark-disjoint.",
            "repbench_no_official_overlap excludes StrongREJECT from harmful training.",
        ],
    }
    dump_json(args.output_dir / "manifest.json", manifest)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
