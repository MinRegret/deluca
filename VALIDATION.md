# Reproducing the archive checks

Use the [Python 3.12 environment](CONTRIBUTING.md). Run the tests from the checkout root and run the notebooks with `python scripts/check_notebooks.py`. The runner opens each file in a separate IPython process with the notebook's directory as its working directory. It stops on the first error. It leaves the tracked files free of saved output.

For the original research code use [74ba003](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d). [1a40670](https://github.com/MinRegret/deluca/tree/1a40670f0537d5411b92066a381f89ed49e904f8) is the snapshot immediately before this review. Changes to costs, timing, initial states and optimizers can change the numbers.

## What the tests check

The reference text is Hazan and Singh, [Introduction to Online Control, version 1.3](https://www.ehazan.com/control/Online-Control-v1.3.pdf). We charge the stage cost at the state where the action is chosen. A controller observing the next state can then recover the disturbance from that transition.

| Method | Reference and numerical check |
| --- | --- |
| LQR and H∞ | Chapters 5–6. Check the discrete Riccati solution, sign of feedback, stability, saddle-point equations and strict feasibility of the finite-horizon disturbance maximization. H∞ uses zero terminal cost. |
| GPC | Chapter 7 and [Agarwal et al., Algorithm 1](https://arxiv.org/abs/1902.08721). Compare the surrogate to an explicit replay, including unequal memory lengths, nonidentity weights and the last available disturbance. The buffer is oldest first. The optional radius bounds the stacked Frobenius norm. |
| BPC | [Gradu, Hallman and Hazan, Algorithm 2](https://arxiv.org/abs/2008.05523). Check unit directions, dimension divided by exploration radius, the delay queue and projection. The two calling conventions receive previous-round or same-round feedback respectively. |
| Disturbance response | [Simchowitz, Singh and Hazan](https://proceedings.mlr.press/v125/simchowitz20a.html). Reconstruct the output under baseline feedback alone. Compare the gradient against a direct rollout that recomputes the hypothetical past actions. |
| Adaptive control | [Gradu et al.](https://proceedings.mlr.press/v211/gradu23a.html). Check expert lifetimes and disturbance reconstruction when dynamics switch. DeLuca selects the highest-weight live expert deterministically. The paper's randomized MARC guarantee does not carry over. |
| iLQR | [Li and Todorov](https://www.scitepress.org/papers/2004/11439/11439.pdf) and [Tassa et al.](https://m.roboti.us/lab/papers/TassaIROS12.pdf). Check backward gains, cross derivatives, singular action curvature and a fixed initial state throughout the line search. The nominal actions replay open loop. |
| PID and stochastic policies | Check the discrete integral and difference, category indexing, stable softmax and discounted returns. |

The derivations are exercised in [controller tests](tests/agents/test_controller_math.py), [disturbance and replay tests](tests/agents/test_archive_compatibility.py) and [simulation tests](tests/test_simulation.py). Numerical agreement on these cases does not prove a general regret bound or reproduce a paper's complete evaluation.

## Scientific reproducibility

### Correction to the paper

In [Gradu et al., DeLuca, §3, p. 3](https://arxiv.org/pdf/2102.09968v1#page=3), the numerator of the centered difference has a sign error. The derivative in coordinate $i$ is approximated by

$$
\frac{f(x+\varepsilon e_i)-f(x-\varepsilon e_i)}{2\varepsilon}.
$$

On three quadrotor initial states, iLQR with this formula ($\varepsilon=0.01$) and iLQR with automatic differentiation gave final costs within 0.00003. The 16 forward evaluations per finite-difference Jacobian count two evaluations for each of eight coordinates. Wall-clock speedups depend on the hardware and the outputs computed. A CPU rerun of Table 1 gave about 334× for warmed JAX dynamics versus Gym steps over ten million steps. It did not reproduce the reported speedup above 1,000×.

### Disturbance-response control with feedback

With $u_t=-K y_t+v_t$, DRC now learns from the output that the baseline feedback alone would have produced. The [previous revision](https://github.com/MinRegret/deluca/tree/49b20224f2667c77571003f5a273f063cdc79800) subtracted the effect of all actions. This reconstructed a potentially unstable open-loop trajectory even with a stabilizing gain.

For $F=A-BKC$ and $z_0=0$, the corrected controller forms $y_t^0=y_t-Cz_t$ and updates $z_{t+1}=Fz_t+B(u_t+Ky_t)$. Its loss replays only the additive corrections through the closed-loop dynamics. This specializes [Simchowitz et al., Appendix G.2](https://proceedings.mlr.press/v125/simchowitz20a/simchowitz20a.pdf#page=47) to static output feedback. Choose $K$ to stabilize $F$. With $K=0$, the plant itself should be stable.

Run `python scripts/check_drc.py` after [installation](CONTRIBUTING.md). The first check fixes $A=1.2$, $B=C=x_0=1$, $K=0.7$ and zero noise. At the same explicit settings, the previous state magnitude at step 100 was about 49 million. The corrected state stays finite for 250 steps and falls below $10^{-6}$ by step 30.

The second check varies the initial state across 250 seeds of the stable sinusoidal example, holding controller initialization fixed. Each run averages $\|x_t\|^2+\|u_t\|^2$ over 100 steps. For DRC without baseline feedback, the separate change in defaults has the following effect.

| Initial step | Stacked Frobenius radius | Runs with mean cost above 100 |
| --- | --- | --- |
| 0.03 | 1,000 | 59 / 250 |
| 0.01 | 1,000 | 3 / 250 |
| 0.01 | 1 | 0 / 250 |

The last row gives the new defaults. These are empirical choices for the example. Other scales may require different values of `lr_scale` and `RM`.

## Two experiments in online learning

The numbers below come from the notebooks with their default settings. Both examples compare the learner to a fixed policy selected in hindsight on the same input sequence. A single run cannot establish a regret bound.

### Obstacle avoidance

[Snyder et al.](https://proceedings.mlr.press/v229/snyder23a/snyder23a.pdf#page=4) use DeLuca for the simulation in §5.1 and report a separate quadruped experiment in §5.2. The [notebook](examples/agents/obstacle_avoidance.ipynb) uses a single lateral coordinate, a known map, a one-step reward and 317 candidate policies. Each candidate follows its own trajectory under the same gusts. The notebook checks that changing future gusts leaves earlier actions unchanged and that replaying the winning policy recovers its score.

| Policy | Total reward | Minimum clearance | Discs hit |
| --- | ---: | ---: | ---: |
| Centerline | 111.07 | −0.330 | 5 |
| Online, seed 0 | 153.74 | −0.214 | 1 |
| Online, seed 1 | 154.54 | 0.240 | 0 |
| Best fixed on the grid | 158.15 | 0.371 | 0 |

Clearance is the minimum distance from any path segment to a disc center, minus the disc radius. The reward uses distances to centers and the simulation continues after contact. High reward alone cannot certify collision avoidance.

### Adversarial disturbances

The [notebook](examples/agents/adversarial_disturbances.ipynb) restricts the Memory Online Trust Region generator of [Ghai et al., Algorithm 1](https://proceedings.mlr.press/v144/ghai21a/ghai21a.pdf#page=7) to one gain on the previous command, with a 16-step replay. Fixed open-loop commands make the input sequence identical across runs. The scalar quadratic attains its maximum at an endpoint, so we can solve each perturbed problem exactly.

Over 240 steps, the online generator induces a mean cost of 1.9747. The expected mean for independent random signs of equal energy is 0.9284, computed using the state variance. The best fixed gain in hindsight gives 2.0369. Higher cost means a more effective disturbance. The notebook checks timing, energy, causality and the affine replay against DeLuca. This example omits the paper’s AirSim study and does not certify robustness.

## Reading the examples

- The linear simulator now incorporates process noise before computing the observation. The switching experiments use the same disturbance sequence for each controller.
- Pendulum and MountainCar return rewards. Their planning costs are the negatives of those rewards. The quadrotor reports a cost directly. The MountainCar notebook explicitly supplies a smooth planning cost because the goal bonus has zero derivative away from the threshold.
- The lung examples use the archived simulation parameters and, where applicable, the bundled learned weights. The loader ignores transient Torch histories and reads the stored NumPy weights. Use only trusted pickle files. These are research simulations. They have no clinical validation.
- The [renderer tests](tests/test_rendering.py) exercise RGB frames with Matplotlib's noninteractive backend. Displaying an interactive window requires a local graphical session.
