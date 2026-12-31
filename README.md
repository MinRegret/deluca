# DeLuca — Online Learning for Control

[DeLuca](https://www.minregret.com/deluca/) is a JAX library for differentiable simulation and control. How well can a controller learn as it acts? Regret measures the gap between its performance and that of the best controller in a chosen class in hindsight. We can also give the learner the opposite task and ask it to find disturbances that expose a controller’s weaknesses.

**Research archive.** This repository is open for selected updates to the code and examples. The [original source tree](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d) preserves the earlier research version.

## Using the archive

See the [Python 3.12 setup and test instructions](CONTRIBUTING.md) and the [example notebooks](examples/). The [validation notes](VALIDATION.md) map the controllers to the papers and control book, describe the numerical checks, and explain differences from the published algorithms. The corrected code can give different results from the original experiments.

The library and comparative experiments use JAX. From a checkout, run `python -m pip install -e .` for the library. Only Acrobot, CartPole, MountainCar and Pendulum need Gym. For those environments, use `python -m pip install -e '.[environments]'`.

GPC, DRC, BPC and the spectral methods use **AdaGrad-Norm** by default. Pass `decay=False` for a constant step. With `decay=True`, BPC uses inverse time to the power 3/4 and the others use inverse time. See the [GPC and DRC experiments](VALIDATION.md#step-sizes-for-gpc-and-drc), [Adaptive and BPC checks](VALIDATION.md#adaptive-and-bandit-control) and [how DRC implements Chapter 15’s Gradient Response Controller](VALIDATION.md#chapter-15-and-grc).

## Start in Colab

The five tutorials below are self-contained. They show how to compute each gradient in NumPy, use SciPy for numerical routines and Matplotlib for plots, and run without DeLuca, JAX or Gym. You can also save any one notebook and run it offline.

The two [ICML tutorials](https://www.ehazan.com/control/tutorials/) include interactive replays.

1. [Online nonstochastic control](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/tutorials/online-control.ipynb) compares feedback controllers under six disturbance patterns.
2. [Adversarial disturbances for controller verification](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/tutorials/controller-verification.ipynb) learns disturbances from past commands and reports their energy alongside the controller's cost.

See the [source notebooks](examples/tutorials/), their [MIT license](examples/tutorials/LICENSE) and the [changes to the original examples](VALIDATION.md#icml-tutorials).

## Spectral prediction and control

How much history can a few fixed filters capture? Start with prediction, then try control with full and partial observations of the same two-state system.

| Paper | Agent | Notebook | Run |
| --- | --- | --- | --- |
| [Learning Linear Dynamical Systems via Spectral Filtering](https://proceedings.neurips.cc/paper_files/paper/2017/hash/165a59f7cf3b5c4396ba65953d679f17-Abstract.html) · NeurIPS 2017 | `SpectralFiltering(input_dim, output_dim)` | [Predict from input history](examples/agents/spectral_filtering.ipynb) | [Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/spectral_filtering.ipynb) |
| [A New Approach to Controlling Linear Dynamical Systems](https://proceedings.iclr.cc/paper_files/paper/2026/hash/d04f5068622d6e267e4d6e4d6bc1e30b-Abstract-Conference.html) · ICLR 2026 | `OSC(A, B)` | [Filter recovered disturbances](examples/agents/online_spectral_control.ipynb) | [Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/online_spectral_control.ipynb) |
| [Efficient Spectral Control of Partially Observed Linear Dynamical Systems](https://papers.nips.cc/paper_files/paper/2025/hash/c089f19038fba90268b46b316a14cf00-Abstract-Conference.html) · NeurIPS 2025 | `DSC(A, B, C)` | [Control from one sensor](examples/agents/double_spectral_control.ipynb) | [Colab](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/double_spectral_control.ipynb) |

The [JAX experiment on 16 systems](https://colab.research.google.com/github/MinRegret/deluca/blob/dev/examples/agents/spectral_methods.ipynb) uses the three implementations in `deluca.agents`. Call `predictor.predict(x)` to read a prediction and `predictor.update(x, y)` once the target arrives. For control, `u = controller(observation)` chooses the action and learns in one call. Both spectral controllers assume stable dynamics or a stabilizing gain `K` for baseline feedback. See the [algorithms, assumptions and comparisons with GPC, DRC and LQR](VALIDATION.md#spectral-prediction-and-control).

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
