# Evaluation and benchmarks

[Metrics](metrics.py) computes perplexity and top-k accuracy from logits
`[batch, sequence, vocabulary]` and targets `[batch, sequence]`. Targets with
the ignore index (default `-100`) are excluded. `evaluate_model` aggregates
results over a data loader.

[Benchmarks](benchmark.py) time inference and training. `BenchmarkResults`
stores durations in seconds. Record the device, input shape, batch size,
warm-up and run counts when comparing timings. See the
[analysis guide](../../docs/guides/analysis.md).
