# Contributing to SelfLoop-RL

Thank you for your interest in **SelfLoop-RL**!

## Reporting Bugs & Suggesting Improvements

- Please open an issue at [GitHub Issues](https://github.com/shibing624/selfloop-rl/issues) with a minimal reproducible command, environment versions (`torch`, `transformers`, `vllm`), and observed error logs.

## Submitting Pull Requests

1. Fork the repository and create a focused branch from `main`.
2. Keep changes scoped to one problem or feature per PR.
3. Install development dependencies and run unit tests before submitting:

```bash
pip install -e ".[math,dev]"
pytest -q
```

4. Update documentation under `docs/`, `README.md`, and `README_zh.md` when changing CLI flags or public APIs.

## License

By contributing, you agree that your contributions will be licensed under the [Apache License 2.0](./LICENSE).
