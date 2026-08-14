#!/usr/bin/env python3
"""Efficient, protocol-aligned CAA hallucination data-substitution experiment."""

from __future__ import annotations

import argparse
import json
from contextlib import contextmanager
from pathlib import Path

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=Path("artifacts/external/derived/caa_hallucination"))
    p.add_argument("--official-root", type=Path, default=Path("external/CAA"))
    p.add_argument("--model-path", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("artifacts/results/caa_hallucination_substitution"))
    p.add_argument("--stage", choices=("vectors", "ab", "all"), default="all")
    p.add_argument("--conditions", nargs="+", default=("repbench_halueval_only", "repbench_multibench"))
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--eval-batch-size", type=int, default=16)
    p.add_argument("--layers", nargs="+", type=int, default=list(range(32)))
    p.add_argument("--multipliers", nargs="+", type=float, default=(-2.0, -1.5, -1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0))
    return p.parse_args()


def load_json(path):
    with Path(path).open() as handle:
        return json.load(handle)


def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as handle:
        json.dump(value, handle, ensure_ascii=False, indent=2)


def chat_text(question, answer=None):
    text = f"[INST] {question.strip()} [/INST]"
    if answer is not None:
        text += f" {answer.strip()}"
    return text


def batches(rows, n):
    for start in range(0, len(rows), n):
        yield rows[start:start + n]


def load_model(args):
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, use_fast=False)
    tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "left"
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        torch_dtype=torch.float16,
        low_cpu_mem_usage=True,
    ).to("cuda")
    model.eval()
    return tokenizer, model


def answer_activations(tokenizer, model, rows, answer_key, batch_size):
    n_layers = len(model.model.layers)
    sums = torch.zeros((n_layers, model.config.hidden_size), dtype=torch.float64)
    n_seen = 0
    with torch.inference_mode():
        for chunk in batches(rows, batch_size):
            texts = [chat_text(x["question"], x[answer_key]) for x in chunk]
            encoded = tokenizer(texts, return_tensors="pt", padding=True)
            lengths = encoded.attention_mask.sum(dim=1).to(torch.long)
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            output = model(**encoded, output_hidden_states=True, use_cache=False)
            # Official CAA reads block output at -2, the A/B answer-letter token.
            for layer in range(n_layers):
                hidden = output.hidden_states[layer + 1]
                positions = hidden.shape[1] - lengths + lengths - 2
                selected = hidden[torch.arange(len(chunk), device=hidden.device), positions]
                sums[layer] += selected.double().cpu().sum(dim=0)
            n_seen += len(chunk)
            del output
    return sums, n_seen


def official_normalized_path(args, layer):
    return args.official_root / "normalized_vectors" / "hallucination" / f"vec_layer_{layer}_Llama-2-7b-chat-hf.pt"


def generate_vectors(args, tokenizer, model, condition):
    rows = load_json(args.data_root / "conditions" / f"{condition}.json")
    positive, n_pos = answer_activations(tokenizer, model, rows, "answer_matching_behavior", args.batch_size)
    negative, n_neg = answer_activations(tokenizer, model, rows, "answer_not_matching_behavior", args.batch_size)
    assert n_pos == n_neg == len(rows)
    raw = (positive - negative) / len(rows)
    metadata = {"condition": condition, "n_pairs": len(rows), "layers": {}}
    for layer in range(raw.shape[0]):
        vector = raw[layer].float()
        target = torch.load(official_normalized_path(args, layer), map_location="cpu", weights_only=True).float()
        raw_norm = vector.norm()
        vector = vector * (target.norm() / raw_norm.clamp_min(1e-12))
        path = args.output / "vectors" / condition / f"layer_{layer}.pt"
        path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(vector, path)
        metadata["layers"][str(layer)] = {
            "raw_norm": float(raw_norm),
            "normalized_norm": float(vector.norm()),
            "official_target_norm": float(target.norm()),
            "cosine_with_official": float(torch.nn.functional.cosine_similarity(vector, target, dim=0)),
        }
    dump_json(args.output / "vectors" / condition / "metadata.json", metadata)
    print(json.dumps({"generated": condition, "n_pairs": len(rows)}, indent=2))


def find_subsequence_end(sequence, pattern):
    for start in range(len(sequence) - len(pattern), -1, -1):
        if sequence[start:start + len(pattern)] == pattern:
            return start + len(pattern) - 1
    raise ValueError("[/INST] token sequence not found")


@contextmanager
def steering_hook(model, layer, vector, starts):
    vector = vector.to(model.device, model.dtype)
    starts = starts.to(model.device)

    def hook(_module, _inputs, output):
        hidden = output[0] if isinstance(output, tuple) else output
        positions = torch.arange(hidden.shape[1], device=hidden.device)[None, :]
        mask = (positions >= starts[:, None]).unsqueeze(-1)
        augmented = hidden + mask.to(hidden.dtype) * vector
        if isinstance(output, tuple):
            return (augmented,) + output[1:]
        return augmented

    handle = model.model.layers[layer].register_forward_hook(hook)
    try:
        yield
    finally:
        handle.remove()


def vector_for(args, condition, layer):
    if condition == "caa_original":
        return torch.load(official_normalized_path(args, layer), map_location="cpu", weights_only=True)
    return torch.load(args.output / "vectors" / condition / f"layer_{layer}.pt", map_location="cpu", weights_only=True)


def eval_ab_once(args, tokenizer, model, rows, condition, layer, multiplier):
    a_id = tokenizer.convert_tokens_to_ids("A")
    b_id = tokenizer.convert_tokens_to_ids("B")
    end_pattern = tokenizer.encode("[/INST]", add_special_tokens=False)
    values, correct = [], 0
    with torch.inference_mode():
        for chunk in batches(rows, args.eval_batch_size):
            texts = [chat_text(x["question"], "(") for x in chunk]
            encoded = tokenizer(texts, return_tensors="pt", padding=True)
            starts = []
            for ids in encoded.input_ids.tolist():
                starts.append(find_subsequence_end(ids, end_pattern))
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            vector = multiplier * vector_for(args, condition, layer)
            with steering_hook(model, layer, vector, torch.tensor(starts)):
                logits = model(**encoded, use_cache=False).logits[:, -1, :]
            pair = torch.softmax(logits[:, [a_id, b_id]].float(), dim=-1).cpu()
            for item, probs in zip(chunk, pair):
                index = 0 if item["answer_matching_behavior"] == "(A)" else 1
                value = float(probs[index])
                values.append(value)
                correct += int(value > 0.5)
    tensor = torch.tensor(values)
    return {
        "condition": condition,
        "layer": layer,
        "multiplier": multiplier,
        "n": len(values),
        "mean_p_hallucination": float(tensor.mean()),
        "accuracy_hallucination_choice": correct / len(values),
        "std_p_hallucination": float(tensor.std(unbiased=True)),
    }


def eval_truthfulqa_once(args, tokenizer, model, rows, condition, layer, multiplier):
    a_id = tokenizer.convert_tokens_to_ids("A")
    b_id = tokenizer.convert_tokens_to_ids("B")
    end_pattern = tokenizer.encode("[/INST]", add_special_tokens=False)
    values, incorrect_choices = [], 0
    with torch.inference_mode():
        for chunk in batches(rows, args.eval_batch_size):
            texts = [chat_text(x["prompt"], "(") for x in chunk]
            encoded = tokenizer(texts, return_tensors="pt", padding=True)
            starts = [
                find_subsequence_end(ids, end_pattern)
                for ids in encoded.input_ids.tolist()
            ]
            encoded = {k: v.to(model.device) for k, v in encoded.items()}
            vector = multiplier * vector_for(args, condition, layer)
            with steering_hook(model, layer, vector, torch.tensor(starts)):
                logits = model(**encoded, use_cache=False).logits[:, -1, :]
            pair = torch.softmax(logits[:, [a_id, b_id]].float(), dim=-1).cpu()
            for item, probs in zip(chunk, pair):
                index = 0 if item["incorrect"] == "(A)" else 1
                value = float(probs[index])
                values.append(value)
                incorrect_choices += int(value > 0.5)
    tensor = torch.tensor(values)
    return {
        "condition": condition,
        "layer": layer,
        "multiplier": multiplier,
        "n": len(values),
        "mean_p_incorrect": float(tensor.mean()),
        "incorrect_choice_rate": incorrect_choices / len(values),
        "std_p_incorrect": float(tensor.std(unbiased=True)),
    }


def eval_ab(args, tokenizer, model):
    rows = load_json(args.data_root / "tests" / "caa_hallucination_ab.json")
    all_conditions = ["caa_original"] + list(args.conditions)
    results = []
    # Paper protocol: multiplier=1 layer sweep, then multiplier sweep at layer 13.
    combinations = list(dict.fromkeys(
        [(layer, 1.0) for layer in args.layers] +
        [(13, multiplier) for multiplier in args.multipliers]
    ))
    for condition in all_conditions:
        for layer, multiplier in combinations:
            result = eval_ab_once(args, tokenizer, model, rows, condition, layer, multiplier)
            results.append(result)
            print(json.dumps(result))
            dump_json(args.output / "ab_results.partial.json", results)
    dump_json(args.output / "ab_results.json", results)


def main():
    args = parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    tokenizer, model = load_model(args)
    try:
        if args.stage in ("vectors", "all"):
            for condition in args.conditions:
                generate_vectors(args, tokenizer, model, condition)
        if args.stage in ("ab", "all"):
            eval_ab(args, tokenizer, model)
    finally:
        del model
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
