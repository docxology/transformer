# Getting started

A small, inspectable PyTorch transformer for learning how causal attention and residual updates work. A forward pass can return the tensors used by the analysis and visualization code alongside vocabulary logits. Examples use synthetic token IDs and initialized model weights.

## Run the local checks

```bash
python -m pytest -q
```

Inspect [../verification.md](../verification.md) for what each check proves and
[../repository-standard.md](../repository-standard.md) for the repository
contract.
