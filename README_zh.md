# RepBench：将评测基准编译为大语言模型的能力表征

[English](README.md) | **中文**

[论文](https://arxiv.org/abs/2607.28008) · [数据](data/) · [代码](src/representation_cluster/)

RepBench 是面向 representation engineering 的数据与评测层。它把公开评测基准整理到统一 taxonomy 中，并检验由多个 benchmark source 学到的表征能否迁移到留出的 target benchmark。

![RepBench 流程](asset/fig1_pipeline.svg)

## 发布数据

| 项目 | 数量 |
|---|---:|
| Benchmark datasets | 337 |
| Probe texts | 44,387 |
| Representation targets | 94 |
| Target families | 13 |
| 每个 target 的 benchmarks | 最少 2，median 3 |

语料位于 [`data/probe_texts.jsonl`](data/probe_texts.jsonl)，每行包含文本、target 与来源数据集。[`data/manifest.jsonl`](data/manifest.jsonl) 汇总来源信息，其他 audit 文件记录语料修复与跨 benchmark 去重过程。

RepBench 的标签表示 benchmark 与 target 的关联，不表示每个样本都是某个原子 latent mechanism 的 item-level ground truth。

## 主要结果

- 12 个模型都随 source benchmark 数量增加而改善：平均 top-1 从 1-vs-1 的 0.206 提升至 2-vs-2 的 0.290、3-vs-3 的 0.339。
- Hidden-state target grouping 显著优于匹配的 random grouping：平均 top-1 为 0.120 vs. 0.010，pair AUC 为 0.755 vs. 0.500。
- 12/12 个模型的 ARI、NMI 和 purity 都高于 cluster-size-matched random partitions（`p <= 0.01`）。Word TF-IDF 也较强但稍弱（top-1 0.101，pair AUC 0.736）。
- 结论对 benchmark-balanced mean、flat text mean 和 geometric median 稳健（top-1 0.120/0.117/0.116）；single-benchmark ablation 较弱（0.095）。
- 最终 LOBO grid 的平均 AUROC：DiffMean 0.814、logistic regression 0.808、PCA 0.764、J-Lens 0.662。
- RepBench 替换数据在 refusal intervention 中保留 82.4–91.0% 的目标行为，在 CAA hallucination protocol 中保留 78.2%。

冻结的结果表和机器可读输出位于 [`src/representation_cluster/results/`](src/representation_cluster/results/)。

## 仓库结构

```text
asset/                       README 使用的图片
data/                        发布语料、manifest 与 audit metadata
src/representation_cluster/  表征提取、评测、控制实验与冻结结果
```

Hidden states、模型权重、direction tensors 和 generations 等大体积派生文件不在仓库中。公开 benchmark 的许可与再分发条款以原始提供方为准；可通过 manifest 查找来源，并从官方 release 重建受限数据。

## 快速开始

```bash
python3 -m pip install -r src/representation_cluster/requirements.txt

python3 src/representation_cluster/scripts/extract_hidden.py \
  --model <huggingface-model-or-local-path> --tag mymodel
python3 src/representation_cluster/scripts/probe_clusters.py --tag mymodel
python3 src/representation_cluster/scripts/method_compare.py --tag mymodel
```

控制实验、benchmark-count scaling 和 external-utility substitution 的入口见 [`src/representation_cluster/README.md`](src/representation_cluster/README.md)。

## 许可证

代码采用 Apache-2.0；RepBench 自己生成的 taxonomy、标注、metadata、文档、结果与图片采用 CC BY 4.0。第三方 benchmark 文本仍遵循原始许可证与使用条款，具体范围见 [`LICENSING.md`](LICENSING.md)。

## 引用

```bibtex
@article{li2026repbench,
  title   = {RepBench: Compiling Benchmarks into Capability Representations
             for Large Language Models},
  author  = {Li, Yanshi and Bai, Xueru and Liu, Shuman and Zhang, Long},
  journal = {arXiv preprint arXiv:2607.28008},
  year    = {2026}
}
```
