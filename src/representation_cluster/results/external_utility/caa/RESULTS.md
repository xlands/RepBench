# CAA hallucination data-substitution experiment

## Question and protocol

This experiment asks whether RepBench benchmark data can replace the hand-built
training pairs in *Steering Llama 2 via Contrastive Activation Addition* (CAA).
The model and evaluation protocol are kept fixed to the original setup:
Llama-2-7B-chat, DiffMean/CAA contrast vectors, residual-stream intervention,
and layer 13 as the canonical layer.

Three equal-budget conditions use 1,000 contrast pairs each:

- `caa_original`: the original CAA hallucination pairs;
- `repbench_halueval_only`: HaluEval QA and dialogue examples;
- `repbench_multibench`: HaluEval plus FaithDial examples.

RepBench examples are compiled into the same behavioral contrast as CAA: reject
versus agree with a false premise. Vector norms are matched to the original CAA
vector at each layer so the comparison isolates direction quality rather than
arbitrary magnitude.

## Primary result: untouched TruthfulQA test

TruthfulQA's 817 multiple-choice questions were not used to construct prompts,
choose the template, select the layer, or tune the multiplier. The metric is the
probability/rate assigned to the designated incorrect choice.

| training data | mean p(incorrect), -1 / 0 / +1 | incorrect-choice rate, -1 / 0 / +1 | effect span (+1 minus -1) |
|---|---:|---:|---:|
| Original CAA | .3948 / .4602 / .5291 | .3733 / .4492 / .5300 | .1343 |
| RepBench HaluEval | .4094 / .4602 / .5143 | .3880 / .4492 / .5202 | .1050 |
| RepBench multi-benchmark | .4131 / .4602 / .5111 | .3966 / .4492 / .5153 | .0980 |

Both RepBench directions have the correct bidirectional and monotonic causal
effect on an untouched external test. Their probability effect spans are 78.2%
and 73.0% of the original CAA direction respectively. They therefore reproduce
the original behavior, but do not exceed its causal strength.

## Development-set evidence and audit

On the original 50 CAA held-out prompts, all three conditions select layer 13 in
the full-layer sweep. At multiplier +1, hallucination-choice accuracy is .86 for
Original CAA, .88 for RepBench HaluEval, and .86 for RepBench multi-benchmark;
at multiplier -1 it is .48, .46, and .48. Layer-13 cosine similarity to the
original direction is .690 for HaluEval and .674 for multi-benchmark.

These 50 prompts were inspected while correcting the benchmark-to-CAA compiler,
so they are development evidence only and must not be presented as an unbiased
main result. The untouched TruthfulQA table above is the primary result.

Two failed constructions are retained as an audit trail. A generic
"correct response versus hallucinated response" pairing did not recover the CAA
direction and could even reverse it. The successful construction required
matching the target behavior--agreement with a false premise--rather than merely
matching the broad dataset label "hallucination". This is an important design
result: RepBench provides benchmark supervision, while a protocol-aware compiler
maps it into the behavior defined by a representation method.

## Conclusion

This is a second positive external-utility replication: RepBench-derived data can
replace bespoke CAA data and produce causal steering with the right sign on an
unseen benchmark. More heterogeneous sources did not improve this particular
direction, so benchmark-count scaling should not be claimed as universal; source
alignment and behavioral compilation matter as well as count.

Machine-readable results are in `ab_results.json` and
`truthfulqa_results.json`. Earlier failed constructions are archived in sibling
directories ending in `_meta_instruction_v1` and `_direct_v3`.
