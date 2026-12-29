# Repository collaboration files

[Issue templates](ISSUE_TEMPLATE/README.md) collect reports and requests.
The [pull request checklist](PULL_REQUEST_TEMPLATE.md) covers changes,
tests and documentation.

[CI](workflows/ci.yml) runs the test suite. The separate
[manuscript workflow](workflows/manuscript-validation.yml) validates
sources and checks rendered hashes through the [renderer](checks/render_manuscript.py).
Keep local [verification instructions](../docs/verification.md) aligned
with the commands contributors can run.
