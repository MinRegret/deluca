# Working with the archive

The research archive is open for selected updates on `dev`. To extend DeLuca, fork the repository and work in your own copy.

## Run the six standalone tutorials

Each notebook contains its own NumPy implementation and uses the standard scientific Python packages in Colab. To run the six from a fresh local environment without installing DeLuca, JAX or Gym, use

```sh
python -m pip install numpy scipy matplotlib ipython nbformat
python scripts/check_notebooks.py --tutorials
```

## Run the full checks

From the repository root, use Python 3.12 in a fresh virtual environment. The [test requirements](requirements-test.txt) include Gym for the classic environments and Pathos for parallel experiments. The base installation supports single-process experiments. To add parallel workers only, run `python -m pip install -e '.[parallel]'`.

```sh
python3.12 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-test.txt -e .
python -m pip check
python -m pytest -q
python scripts/check_notebooks.py
```

The runner checks all 28 notebooks in separate processes. It runs each standalone tutorial in an empty working directory and blocks imports of DeLuca, JAX and Gym. Run `python scripts/check_prediction.py --holdout` to reproduce the [sequence prediction results](VALIDATION.md#predicting-a-sequence) and `python scripts/check_spectral.py --holdout` to reproduce the [spectral prediction and control tables](VALIDATION.md#spectral-prediction-and-control). The [validation notes](VALIDATION.md) also cover [Adaptive and BPC](VALIDATION.md#adaptive-and-bandit-control) and the [tutorial corrections](VALIDATION.md#icml-tutorials).

## Historical material

The [last JAX version](https://github.com/MinRegret/deluca/tree/jax-archive) preserves the previous library and examples. Development on `dev` uses NumPy.

The [original source tree](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d) preserves the code before the archive updates. Its [contributor guide](https://github.com/MinRegret/deluca/blob/74ba003fb24cae78f86016f6e1de3aeeff25d89d/CONTRIBUTING.md) documents the former development process.
