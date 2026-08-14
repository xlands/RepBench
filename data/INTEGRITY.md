# Released corpus integrity

Status: **PASS**.

- Released rows: 44,387
- Representation targets: 94
- Benchmark datasets: 337
- Every target is backed by at least two benchmark sources (median 3).
- The final cross-benchmark deduplication pass removed 207 rows and 232 duplicate target–text edges from the repaired pre-dedup corpus.
- Asset pointers: 0

[`corpus_audit.json`](corpus_audit.json) records the five-target source repair. [`cross_benchmark_dedup_audit.json`](cross_benchmark_dedup_audit.json) records the final ownership decisions for texts shared across benchmark sources.
