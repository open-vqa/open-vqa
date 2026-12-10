# Contributing

By contributing to OpenVQA, you agree that your contributions will be licensed
under the same terms as stated in the [LICENSE](./LICENSE.md), unless explicitly
stated otherwise by you and accepted by the OpenVQA maintainers.

## Running the tests

From the repository root, in an environment set up with `requirements.txt`:

```bash
python -m pip install -e ".[test]"
python -m pytest                  # everything, including the notebooks (about 3 minutes)
python -m pytest -m "not slow"    # without the notebooks (about 1.5 minutes)
```

GitHub runs the same tests on every push and pull request, on Linux, Windows and
macOS ([.github/workflows/tests.yml](.github/workflows/tests.yml)). When you add a
feature, add a test that compares it with a known answer.
