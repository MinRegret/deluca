# Working with the archive

This repository is read-only. To extend DeLuca, fork the repository and work in your own copy.

## Run the checks

From the repository root, use Python 3.12 in a fresh virtual environment. The [test requirements](requirements-test.txt) specify the CPU dependencies used for the archive.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt -e .
python -m pip check
python -m pytest -q
python scripts/check_notebooks.py
```

The runner checks all 21 notebooks in separate processes. The [validation notes](VALIDATION.md) describe the scope and the differences from the research version.

## Historical material

The [original source tree](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d) preserves the code before the archive updates. Its [contributor guide](https://github.com/MinRegret/deluca/blob/74ba003fb24cae78f86016f6e1de3aeeff25d89d/CONTRIBUTING.md) documents the former development process.
