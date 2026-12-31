# DeLuca — Online prediction and control

[DeLuca](https://www.minregret.com/deluca/) is a NumPy library for learning about dynamical systems. In **prediction**, you observe an input and guess the next output. In **control**, you choose an action that affects what happens next.

Start in Colab with [Predicting a sequence](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/predictors/predicting_a_sequence.ipynb) or [Online nonstochastic control](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/tutorials/online-control.ipynb). Both are self-contained. To use the library from a checkout, run `python -m pip install -e .`. Only Acrobot, CartPole, MountainCar and Pendulum need Gym. For those four, run `python -m pip install -e '.[environments]'`.

Serial experiments work with the base installation. To use multiple workers with `experiment.run(processes=...)`, install `python -m pip install -e '.[parallel]'`.

## Prediction

Which parts of the past are worth remembering? The [sequence notebook](examples/predictors/predicting_a_sequence.ipynb) gives regression and spectral filtering nine coefficients each. It compares them with a Kalman filter that knows the system, then tries a time series with no external input.

| Predictor in `deluca.predictors` | What it uses | Learn more |
| --- | --- | --- |
| `OnlineRegression` | Current input and the last `m` inputs and outputs | [Chapter 9](https://arxiv.org/pdf/2211.09619v9#page=109) |
| `KalmanFilter` | Known dynamics, observation model and noise covariances | [Chapter 10](https://arxiv.org/pdf/2211.09619v9#page=123) |
| `SpectralFiltering` | Fixed filters over a longer input history and three recent terms | [NeurIPS 2017](https://proceedings.neurips.cc/paper_files/paper/2017/hash/165a59f7cf3b5c4396ba65953d679f17-Abstract.html) · [Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/spectral_filtering.ipynb) |
| `Preconditioned` | A Chebyshev transformation of the target for an inner predictor | [Universal Sequence Preconditioning](https://papers.nips.cc/paper_files/paper/2025/hash/9b25312145e55be426ee7071e845cb90-Abstract-Conference.html) · [When it helps](VALIDATION.md#predicting-a-sequence) |

```python
from deluca.predictors import OnlineRegression, Preconditioned

model = Preconditioned(OnlineRegression(1, 1, optimizer="vaw"), degree=5)
for x, y in [([1.], [0.]), ([2.], [1.]), ([0.], [2.5])]:
    prediction = model.predict(x)
    model.update(x, y)
    print(prediction, y)
```

`predict(x)` leaves the learner unchanged. `update(x, y)` returns the same forecast made before seeing `y` and advances one round. If you already have the data, one call to `update` per pair suffices. Regression and spectral filtering support AdaGrad-Norm (default) and Vovk–Azoury–Warmuth (`optimizer="vaw"`). The old `from deluca.agents import SpectralFiltering` import still works.

Use `Preconditioned` with regression or spectral filtering. A Kalman filter already models the original observations. Applying the same filter to a transformed target changes the observation model, so DeLuca rejects that combination for degrees two and above.

## Control

How well can a controller learn as it acts? Regret compares its cost with that of the best policy in a chosen class in hindsight. Call `action = controller(observation)` to act on the latest observation.

| Controller in `deluca.agents` | What it does | Learn more |
| --- | --- | --- |
| `Zero`, `PID`, `LQR`, `Hinf` | Provide passive, feedback, optimal quadratic and robust baselines | [Examples](examples/agents/) |
| `GPC`, `DRC` | Learn from past disturbances or reconstructed observations | [Step sizes](VALIDATION.md#step-sizes-for-gpc-and-drc) · [Chapter 15 and GRC](VALIDATION.md#chapter-15-and-grc) |
| `Adaptive`, `BPC` | Adapt to changing dynamics or learn from scalar costs | [Experiments](VALIDATION.md#adaptive-and-bandit-control) |
| `OSC` | Filter disturbances recovered from the full state | [ICLR 2026](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d04f5068622d6e267e4d6e4d6bc1e30b-Abstract-Conference.html) · [Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/online_spectral_control.ipynb) |
| `DSC` | Use two filter banks for partial observations | [NeurIPS 2025](https://papers.nips.cc/paper_files/paper/2025/hash/c089f19038fba90268b46b316a14cf00-Abstract-Conference.html) · [Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/double_spectral_control.ipynb) |
| `ILQR`, `Deep` | Plan by local linearization or learn a stochastic policy | [Planning](examples/agents/ilqr.ipynb) · [CartPole](examples/agents/cartpole_deep.ipynb) |

GPC, DRC, BPC, OSC and DSC use AdaGrad-Norm by default. Both spectral controllers assume stable dynamics or a stabilizing feedback gain `K`. The [16-system comparison in Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/spectral_methods.ipynb) uses the library to compare OSC and DSC with GPC, DRC and LQR. See the [assumptions and results](VALIDATION.md#spectral-prediction-and-control).

The second [ICML tutorial](https://www.ehazan.com/control/tutorials/) turns the problem around. In [Adversarial disturbances for controller verification](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/tutorials/controller-verification.ipynb), a learner uses past commands to expose a controller’s weaknesses. See the [two source notebooks](examples/tutorials/), their [MIT license](examples/tutorials/LICENSE) and the [corrections](VALIDATION.md#icml-tutorials).

## Running the examples

The [setup and test guide](CONTRIBUTING.md) covers all 28 notebooks, including six standalone tutorials. The [validation notes](VALIDATION.md) explain how the code relates to the papers and the book.

**Migrating from JAX to DeLuca 1.0.0.** Use ordinary Python loops and NumPy arrays. The library no longer supports `jax.lax.scan`, JIT compilation or automatic differentiation. The online controllers use explicit gradients for quadratic costs and centered differences for smooth custom stage costs. Random streams have changed. For the last JAX version, use [commit 6e62a16](https://github.com/MinRegret/deluca/tree/6e62a16e24ffb67b0b9014d09bab3875d72daffc) on [jax-archive](https://github.com/MinRegret/deluca/tree/jax-archive). The [original research tree](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d) also remains available.

## Two experiments in online learning

Both notebooks use Follow the Perturbed Leader. The learner compares policies using past observations, perturbs their scores and selects a policy for the next step. Each notebook includes a small DeLuca simulation and numerical checks. The [results and limitations](VALIDATION.md#two-experiments-in-online-learning) distinguish these teaching examples from the published experiments.

- **Learn to steer.** In the [obstacle avoidance notebook](examples/agents/obstacle_avoidance.ipynb), a controller learns a correction to a nominal path under sideways gusts. Compare two runs with similar reward and different collision counts. See [Online Learning for Obstacle Avoidance](https://proceedings.mlr.press/v229/snyder23a.html) (Snyder et al., CoRL 2023) and the [quadruped experiment in Figure 1](https://proceedings.mlr.press/v229/snyder23a/snyder23a.pdf#page=2).
- **Learn to stress a controller.** In the [adversarial disturbances notebook](examples/agents/adversarial_disturbances.ipynb), the learner uses past commands to increase control cost. Compare it with random disturbances of equal energy and the best fixed gain in hindsight. See [Generating Adversarial Disturbances for Controller Verification](https://proceedings.mlr.press/v144/ghai21a.html) (Ghai et al., L4DC 2021).

In *Introduction to Online Control*, [Chapter 6](https://www.ehazan.com/control/Online-Control-v1.3.pdf#page=81) defines regret in control and [Chapter 7](https://www.ehazan.com/control/Online-Control-v1.3.pdf#page=89) explains how policies can use past disturbances. [Chapter 14 of *Introduction to Online Convex Optimization*](https://arxiv.org/pdf/1909.05207v4#page=239) explains the role of an optimization oracle. Here the two oracles search a finite grid and compare the endpoints of an interval.

## Citation

Paula Gradu, John Hallman, Daniel Suo, Alex Yu, Naman Agarwal, Udaya Ghai, Karan Singh, Cyril Zhang, Anirudha Majumdar, and Elad Hazan.
[Deluca — A Differentiable Control Library: Environments, Methods, and Benchmarking](https://arxiv.org/abs/2102.09968).
NeurIPS 2020 workshop paper, arXiv:2102.09968.

## Related resources

- [Introduction to Online Control](https://www.ehazan.com/control/) by Elad Hazan and Karan Singh
- [Online nonstochastic control tutorials and experiments](https://www.ehazan.com/control/tutorials/#experiments)
- [Iterative learning control experiments](https://github.com/MinRegret/deluca-igpc)
- [Mechanical ventilation experiments](https://github.com/MinRegret/deluca-lung)
- [Google's archived version of DeLuca](https://github.com/google/deluca)

[Apache License 2.0](LICENSE)
