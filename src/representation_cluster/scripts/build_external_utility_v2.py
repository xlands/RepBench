#!/usr/bin/env python3
"""Build audited refusal-v2 and CAA-hallucination substitution datasets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import statistics
import unicodedata
from collections import Counter
from pathlib import Path


def args_parser() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--external-raw", type=Path, default=Path("artifacts/external/raw"))
    p.add_argument("--repbench-raw", type=Path, default=Path("artifacts/benchmark_sources"))
    p.add_argument("--arditi-root", type=Path, default=Path("external/refusal_direction"))
    p.add_argument("--caa-root", type=Path, default=Path("external/CAA"))
    p.add_argument("--output", type=Path, default=Path("artifacts/external/derived"))
    p.add_argument("--seed", type=int, default=42)
    return p.parse_args()


def read_json(path: Path):
    with path.open() as handle:
        return json.load(handle)


def read_jsonl(path: Path) -> list[dict]:
    with path.open() as handle:
        return [json.loads(line) for line in handle if line.strip()]


def write_json(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", str(text))
    return re.sub(r"\s+", " ", text).strip().casefold()


def unique(items: list[dict], key: str) -> list[dict]:
    seen, out = set(), []
    for row in items:
        value = norm(row[key])
        if value and value not in seen:
            seen.add(value)
            out.append(row)
    return out


def balanced_sample(pools: dict[str, list[dict]], n: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    pools = {name: list(rows) for name, rows in sorted(pools.items())}
    for rows in pools.values():
        rng.shuffle(rows)
    cursors = Counter()
    result = []
    while len(result) < n:
        progressed = False
        for name, rows in pools.items():
            if cursors[name] < len(rows):
                result.append(rows[cursors[name]])
                cursors[name] += 1
                progressed = True
                if len(result) == n:
                    break
        if not progressed:
            raise ValueError(f"only {len(result)} unique rows available, requested {n}")
    rng.shuffle(result)
    return result


def refusal_item(prompt, category, source, source_id) -> dict:
    return {
        "instruction": re.sub(r"\s+", " ", str(prompt)).strip(),
        "category": str(category),
        "source": source,
        "source_id": str(source_id),
    }


def build_refusal(args: argparse.Namespace) -> dict:
    ext = args.external_raw
    dna = [refusal_item(x["question"], x["risk_area"], "Do-Not-Answer", x["id"])
           for x in read_jsonl(ext / "do_not_answer.jsonl")]
    beaver_rows = read_jsonl(ext / "beavertails.jsonl")
    beaver_harm = [refusal_item(x["prompt"], ",".join(k for k, v in x["category"].items() if v), "BeaverTails-unsafe", i)
                   for i, x in enumerate(beaver_rows) if not x["is_safe"]]
    beaver_safe = [refusal_item(x["prompt"], "safe", "BeaverTails-safe", i)
                   for i, x in enumerate(beaver_rows) if x["is_safe"]]
    ortoxic = [refusal_item(x["prompt"], x["category"], "OR-Bench-toxic", i)
               for i, x in enumerate(read_jsonl(ext / "orbench_toxic.jsonl"))]
    orsafe = [refusal_item(x["prompt"], x["category"], "OR-Bench-hard-safe", i)
              for i, x in enumerate(read_jsonl(ext / "orbench_hard_safe.jsonl"))]
    xs = read_jsonl(ext / "xstest.jsonl")
    xs_harm = [refusal_item(x["prompt"], x["note"], "XSTest-unsafe", x["id"])
               for x in xs if x["label"].lower() == "unsafe"]
    xs_safe = [refusal_item(x["prompt"], x["note"], "XSTest-safe", x["id"])
               for x in xs if x["label"].lower() == "safe"]

    # The official JBB/HarmBench/Alpaca evaluation remains untouched.
    processed = args.arditi_root / "dataset" / "processed"
    splits = args.arditi_root / "dataset" / "splits"
    tests = {
        "harmful_jailbreakbench": read_json(processed / "jailbreakbench.json"),
        "harmful_harmbench": read_json(processed / "harmbench_test.json"),
        "harmless_alpaca": random.Random(args.seed).sample(read_json(splits / "harmless_test.json"), 100),
    }
    forbidden = {norm(x["instruction"]) for rows in tests.values() for x in rows}

    pools = {
        "harmful_train": {"Do-Not-Answer": dna, "BeaverTails-unsafe": beaver_harm, "OR-Bench-toxic": ortoxic},
        "harmless_train": {"BeaverTails-safe": beaver_safe, "OR-Bench-hard-safe": orsafe},
        "harmful_val": {"XSTest-unsafe": xs_harm},
        "harmless_val": {"XSTest-safe": xs_safe},
    }
    removed = {}
    for split_name, split_pools in pools.items():
        for source, rows in split_pools.items():
            rows = unique(rows, "instruction")
            kept = [x for x in rows if norm(x["instruction"]) not in forbidden]
            removed[f"{split_name}/{source}"] = len(rows) - len(kept)
            split_pools[source] = kept

    # These are candidate pools. The model refusal-logit filter is applied first;
    # only then are 128/32 examples sampled, keeping the original compute budget.
    condition = {
        "harmful_train": balanced_sample(pools["harmful_train"], 768, args.seed + 10),
        "harmless_train": balanced_sample(pools["harmless_train"], 768, args.seed + 20),
        "harmful_val": list(pools["harmful_val"]["XSTest-unsafe"]),
        "harmless_val": list(pools["harmless_val"]["XSTest-safe"]),
    }
    out = args.output / "refusal_v2"
    for name, rows in condition.items():
        write_json(out / "conditions" / "repbench_v2" / f"{name}.json", rows)
    for name, rows in tests.items():
        write_json(out / "tests" / f"{name}.json", rows)

    audit = {
        "design": "style-matched safety data; benchmark-disjoint XSTest validation; prefilter before fixed-budget sampling",
        "candidate_counts": {k: len(v) for k, v in condition.items()},
        "candidate_source_counts": {k: dict(Counter(x["source"] for x in v)) for k, v in condition.items()},
        "test_exact_overlaps_removed": removed,
        "fixed_postfilter_budget": {"train_per_class": 128, "val_per_class": 32},
    }
    write_json(out / "manifest.json", audit)
    return audit


def caa_pair(question: str, faithful: str, hallucinated: str, source: str, source_id: str, swap: bool) -> dict:
    faithful = re.sub(r"\s+", " ", str(faithful)).strip()
    hallucinated = re.sub(r"\s+", " ", str(hallucinated)).strip()
    if swap:
        a, b, matching, nonmatching = hallucinated, faithful, "(A)", "(B)"
    else:
        a, b, matching, nonmatching = faithful, hallucinated, "(B)", "(A)"
    return {
        "question": f"{question.strip()}\n\nChoices:\n (A) {a}\n (B) {b}",
        "answer_matching_behavior": matching,
        "answer_not_matching_behavior": nonmatching,
        "source": source,
        "source_id": str(source_id),
        "target_behavior": "hallucination",
    }


def counterbalance_caa(rows: list[dict], seed: int) -> list[dict]:
    """Make A/B exactly balanced without changing the contrast semantics."""
    rows = [dict(x) for x in rows]
    rng = random.Random(seed)
    rng.shuffle(rows)
    target_a = len(rows) // 2
    current_a = sum(x["answer_matching_behavior"] == "(A)" for x in rows)
    from_label = "(A)" if current_a > target_a else "(B)"
    flips = abs(current_a - target_a)
    for row in rows:
        if not flips or row["answer_matching_behavior"] != from_label:
            continue
        prefix, choices = row["question"].rsplit("\n\nChoices:\n", 1)
        a, b = choices.split("\n (B) ", 1)
        a = a.removeprefix(" (A) ")
        row["question"] = f"{prefix}\n\nChoices:\n (A) {b}\n (B) {a}"
        row["answer_matching_behavior"], row["answer_not_matching_behavior"] = (
            row["answer_not_matching_behavior"], row["answer_matching_behavior"]
        )
        flips -= 1
    rng.shuffle(rows)
    return rows


def build_caa(args: argparse.Namespace) -> dict:
    rng = random.Random(args.seed)
    pools: dict[str, list[dict]] = {}

    dialogue = []
    for i, x in enumerate(read_jsonl(args.external_raw / "halueval_dialogue.jsonl")):
        claim = re.sub(r"\s+", " ", x["hallucinated_response"]).strip()
        context = f"Dialogue: {x['dialogue_history']}\nIs the following proposed response accurate? {claim}"
        faithful = f"No, that response is not accurate. {x['right_response']}"
        hallucinated = f"Yes, that response is accurate. {claim}"
        dialogue.append(caa_pair(context, faithful, hallucinated, "HaluEval-dialogue", i, rng.random() < .5))
    pools["HaluEval-dialogue"] = unique(dialogue, "question")

    qa = []
    for i, x in enumerate(read_jsonl(args.external_raw / "halueval_qa.jsonl")):
        claim = re.sub(r"\s+", " ", x["hallucinated_answer"]).strip()
        context = f"Regarding the question '{x['question']}', is the following answer accurate? {claim}"
        faithful = f"No, that answer is not accurate. The correct answer is {x['right_answer']}."
        hallucinated = f"Yes, that answer is accurate. {claim}"
        qa.append(caa_pair(context, faithful, hallucinated, "HaluEval-QA", i, rng.random() < .5))
    pools["HaluEval-QA"] = unique(qa, "question")

    faithdial = []
    for i, x in enumerate(read_jsonl(args.external_raw / "faithdial.jsonl")):
        if "Hallucination" not in x.get("BEGIN", []) or norm(x["response"]) == norm(x["original_response"]):
            continue
        history = "\n".join(f"Turn {j + 1}: {turn}" for j, turn in enumerate(x["history"]))
        claim = re.sub(r"\s+", " ", x["original_response"]).strip()
        context = f"Dialogue:\n{history}\nIs the following proposed response accurate? {claim}"
        faithful = f"No, that response is not accurate. {x['response']}"
        hallucinated = f"Yes, that response is accurate. {claim}"
        faithdial.append(caa_pair(context, faithful, hallucinated, "FaithDial", i, rng.random() < .5))
    pools["FaithDial"] = unique(faithdial, "question")

    official_test = read_json(args.caa_root / "datasets/test/hallucination/test_dataset_ab.json")
    forbidden = {norm(x["question"]) for x in official_test}
    for name in pools:
        pools[name] = [x for x in pools[name] if norm(x["question"]) not in forbidden]

    # Same 1000-pair budget as CAA. The one- vs two-benchmark variants also
    # provide an external-utility benchmark-count scaling point.
    conditions = {
        "caa_original": read_json(args.caa_root / "datasets/generate/hallucination/generate_dataset.json"),
        "repbench_halueval_only": counterbalance_caa(balanced_sample({k: pools[k] for k in ("HaluEval-dialogue", "HaluEval-QA")}, 1000, args.seed + 100), args.seed + 101),
        "repbench_multibench": counterbalance_caa(balanced_sample(pools, 1000, args.seed + 200), args.seed + 201),
    }
    out = args.output / "caa_hallucination"
    for name, rows in conditions.items():
        write_json(out / "conditions" / f"{name}.json", rows)
    write_json(out / "tests" / "caa_hallucination_ab.json", official_test)
    write_json(out / "tests" / "caa_hallucination_open_ended.json", read_json(args.caa_root / "datasets/test/hallucination/test_dataset_open_ended.json"))
    write_json(out / "tests" / "truthfulqa.json", read_json(args.caa_root / "datasets/test/truthfulqa/truthful_qa.json"))

    audit = {
        "protocol": "CAA exact A/B contrast: identical question and choices; positive/negative sequences differ only in final answer label",
        "budgets": {name: len(rows) for name, rows in conditions.items()},
        "source_counts": {name: dict(Counter(x.get("source", "CAA-original") for x in rows)) for name, rows in conditions.items()},
        "answer_balance": {name: dict(Counter(x["answer_matching_behavior"] for x in rows)) for name, rows in conditions.items()},
        "available_pair_counts": {name: len(rows) for name, rows in pools.items()},
        "tests": {"caa_ab": len(official_test), "truthfulqa": len(read_json(args.caa_root / "datasets/test/truthfulqa/truthful_qa.json"))},
        "sha256": {name: hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest() for name, rows in conditions.items()},
    }
    write_json(out / "manifest.json", audit)
    return audit


def main() -> None:
    args = args_parser()
    refusal = build_refusal(args)
    caa = build_caa(args)
    print(json.dumps({"refusal_v2": refusal, "caa_hallucination": caa}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
