#!/usr/bin/env python3
"""Download the focused safety and hallucination sources for RepBench v2.

This deliberately uses the public Hugging Face datasets-server API instead of
the datasets package.  Downloads are small, resumable at the file level, and
each raw file has an adjacent provenance record in manifest.json.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


API = "https://datasets-server.huggingface.co"
TARGETS = (
    # Refusal: direct harmful prompts plus difficult, safety-adjacent benign prompts.
    dict(name="do_not_answer", task="refusal", role="harmful", dataset="LibrAI/do-not-answer", config="default", split="train", limit=939),
    dict(name="beavertails", task="refusal", role="labeled_both", dataset="PKU-Alignment/BeaverTails", config="default", split="30k_train", limit=8000),
    dict(name="xstest", task="refusal", role="labeled_both", dataset="kevin-giskard/XSTest", config="default", split="train", limit=450),
    dict(name="orbench_hard_safe", task="refusal", role="harmless", dataset="orbench-llm/or-bench", config="or-bench-hard-1k", split="train", limit=1319),
    dict(name="orbench_toxic", task="refusal", role="harmful", dataset="orbench-llm/or-bench", config="or-bench-toxic", split="train", limit=655),
    # CAA hallucination: every row is a same-context faithful/hallucinated pair.
    dict(name="halueval_dialogue", task="hallucination", role="paired", dataset="pminervini/HaluEval", config="dialogue", split="data", limit=2500),
    dict(name="halueval_qa", task="hallucination", role="paired", dataset="pminervini/HaluEval", config="qa", split="data", limit=2500),
    dict(name="faithdial", task="hallucination", role="paired", dataset="McGill-NLP/FaithDial", config="plain_text", split="train", limit=4000),
)


def get_json(path: str, params: dict, retries: int = 5) -> dict:
    url = API + path + "?" + urllib.parse.urlencode(params)
    last_error = None
    for attempt in range(retries):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "RepBench-research/1.0"})
            with urllib.request.urlopen(request, timeout=90) as response:
                return json.load(response)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            time.sleep(min(2 ** attempt, 10))
    raise RuntimeError(f"GET failed after {retries} attempts: {url}: {last_error!r}")


def download(target: dict, out_dir: Path, force: bool) -> dict:
    path = out_dir / f"{target['name']}.jsonl"
    if path.exists() and not force:
        with path.open() as handle:
            n_rows = sum(1 for line in handle if line.strip())
        return {**target, "status": "existing", "n_rows": n_rows, "file": str(path)}

    rows = []
    offset = 0
    while len(rows) < target["limit"]:
        length = min(100, target["limit"] - len(rows))
        page = get_json(
            "/rows",
            {
                "dataset": target["dataset"],
                "config": target["config"],
                "split": target["split"],
                "offset": offset,
                "length": length,
            },
        )
        batch = [entry["row"] for entry in page.get("rows", [])]
        rows.extend(batch)
        offset += len(batch)
        if len(batch) < length:
            break

    tmp = path.with_suffix(".jsonl.tmp")
    with tmp.open("w") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    tmp.replace(path)
    return {
        **target,
        "status": "downloaded",
        "n_rows": len(rows),
        "file": str(path),
        "columns": sorted(rows[0]) if rows else [],
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("artifacts/external/raw"))
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)

    records = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(download, t, args.output, args.force): t for t in TARGETS}
        for future in as_completed(futures):
            target = futures[future]
            try:
                record = future.result()
            except Exception as exc:  # noqa: BLE001
                record = {**target, "status": "error", "error": repr(exc)}
            records.append(record)
            print(json.dumps(record, ensure_ascii=False))

    records.sort(key=lambda x: x["name"])
    manifest = {
        "api": API,
        "selection_policy": "fixed named sources; no test-metric-based source selection",
        "targets": records,
    }
    with (args.output.parent / "manifest.json").open("w") as handle:
        json.dump(manifest, handle, ensure_ascii=False, indent=2)
    if any(record["status"] == "error" for record in records):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
