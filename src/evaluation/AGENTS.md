# Maintaining evaluation

Use known logits and targets to test [metrics](metrics.py), including ignored
targets. For [benchmarks](benchmark.py), keep warm-up iterations outside the
measurements and state the device and units when reporting results.

Run `python -m pytest -q tests/test_evaluation.py` from the root. Keep CPU
fixtures small and check the returned statistics without relying on a
particular machine's throughput.
