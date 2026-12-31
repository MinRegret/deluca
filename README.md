# DeLuca — Online Learning for Control

[DeLuca](https://www.minregret.com/deluca/) is a JAX library for differentiable simulation and control. How well can a controller learn as it acts? Regret measures the gap between its performance and that of the best controller in a chosen class in hindsight. We can also give the learner the opposite task and ask it to find disturbances that expose a controller’s weaknesses.

**Research archive.** This repository is open for selected updates to the code and examples. The [original source tree](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d) preserves the earlier research version.

## Using the archive

See the [Python 3.12 setup and test instructions](CONTRIBUTING.md) and the [example notebooks](examples/). The [validation notes](VALIDATION.md) map the controllers to the papers and control book, describe the numerical checks, and explain differences from the published algorithms. The corrected code can give different results from the original experiments.

GPC, DRC and the spectral methods use **AdaGrad-Norm** by default. Pass `decay=True` for inverse-time steps or `decay=False` for a constant step. See the [step-size experiments](VALIDATION.md#step-sizes-for-gpc-and-drc) and [how DRC implements Chapter 15’s Gradient Response Controller](VALIDATION.md#chapter-15-and-grc).

## Spectral prediction and control

How much history can a few fixed filters capture? The [spectral methods notebook](examples/agents/spectral_methods.ipynb) plots the filters and compares the controllers on identical disturbances. These three agents are available from `deluca.agents`.

| Task | Agent | What it filters |
| --- | --- | --- |
| Predict the next output given an input | `SpectralFiltering(input_dim, output_dim)` | Past inputs, with direct terms for the current and previous inputs and the previous output |
| Control from the full state | `OSC(A, B)` | Disturbances recovered from consecutive states and the applied input |
| Control from partial observations | `DSC(A, B, C)` | Natural observations, then the sequence of lifted observations |

Call `predictor.predict(x)` to read a prediction and `predictor.update(x, y)` once the target arrives. For control, `u = controller(observation)` chooses the action and learns in one call. Both spectral controllers assume stable dynamics or a stabilizing gain `K` for baseline feedback. See the [algorithms, assumptions and comparisons with GPC, DRC and LQR](VALIDATION.md#spectral-prediction-and-control).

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
