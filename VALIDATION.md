# Reproducing the archive checks

Use the [Python 3.12 environment](CONTRIBUTING.md). Run the tests from the checkout root and run the notebooks with `python scripts/check_notebooks.py`. The runner starts a separate IPython process for each notebook, stops on the first error and leaves the tracked files free of saved output. The five NumPy tutorials run in empty working directories. Other examples run from their notebook directories.

For the original research code use [74ba003](https://github.com/MinRegret/deluca/tree/74ba003fb24cae78f86016f6e1de3aeeff25d89d). [1a40670](https://github.com/MinRegret/deluca/tree/1a40670f0537d5411b92066a381f89ed49e904f8) predates the controller corrections. [e8259ab](https://github.com/MinRegret/deluca/tree/e8259ab4df4d6bff47911152929f4ae86f8e473d) precedes the change to AdaGrad-Norm. Changes to costs, timing, initial states and optimizers can change the numbers.

## What the tests check

The reference text is Hazan and Singh, [Introduction to Online Control, version 1.3](https://www.ehazan.com/control/Online-Control-v1.3.pdf). We charge the stage cost at the state where the action is chosen. A controller observing the next state can then recover the disturbance from that transition.

| Method | Reference and numerical check |
| --- | --- |
| LQR and H∞ | Chapters 5–6. Check the discrete Riccati solution, sign of feedback, stability, saddle-point equations and strict feasibility of the finite-horizon disturbance maximization. H∞ uses zero terminal cost. |
| GPC | Chapter 7 and [Agarwal et al., Algorithm 1](https://arxiv.org/abs/1902.08721). Compare the surrogate to an explicit replay, including unequal memory lengths, nonidentity weights and the last available disturbance. The buffer is oldest first. The optional radius bounds the stacked Frobenius norm. |
| BPC | [Gradu, Hallman and Hazan, Algorithm 2](https://arxiv.org/abs/2008.05523). Check unit directions, dimension divided by exploration radius, the delay queue and projection. The two calling conventions receive previous-round or same-round feedback respectively. |
| Disturbance response | [Chapters 14–15](#chapter-15-and-grc) and [Simchowitz, Singh and Hazan](https://proceedings.mlr.press/v125/simchowitz20a.html). Reconstruct the output under baseline feedback alone. Compare the gradient against a direct rollout that recomputes the hypothetical past actions. |
| Spectral filtering, OSC and DSC | [Spectral prediction and control](#spectral-prediction-and-control). Check the two Hankel kernels, the convolution lags, counterfactual gradients and projected updates. |
| Adaptive control | [Gradu et al.](https://proceedings.mlr.press/v211/gradu23a.html). Check expert lifetimes and disturbance reconstruction when dynamics switch. DeLuca selects the highest-weight live expert deterministically. The paper's randomized MARC guarantee does not carry over. |
| iLQR | [Li and Todorov](https://www.scitepress.org/papers/2004/11439/11439.pdf) and [Tassa et al.](https://roboti.us/lab/papers/TassaIROS12.pdf). Check backward gains, cross derivatives, singular action curvature and a fixed initial state throughout the line search. The nominal actions replay open loop. |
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

The second check varies the initial state across 250 seeds of the two-state sinusoidal example. It fixes the controller initialization seed and averages $\|x_t\|^2+\|u_t\|^2$ over 100 steps. With inverse-time steps, DRC without baseline feedback gave the following results.

| Initial step | Stacked Frobenius radius | Runs with mean cost above 100 |
| --- | --- | --- |
| 0.03 | 1,000 | 59 / 250 |
| 0.01 | 1,000 | 3 / 250 |
| 0.01 | 1 | 0 / 250 |

The last row was the previous default. Keeping the same radius and switching to AdaGrad-Norm changed the average cost across starts from 0.517 to 0.505 for DRC. For GPC the change in defaults reduced it from 0.827 to 0.623.

### Chapter 15 and GRC

Chapter 14 defines the disturbance-response policy class. The [Gradient Response Controller (GRC), Chapter 15, Algorithm 9](https://arxiv.org/pdf/2211.09619v9#page=184), learns a policy in this class by projected gradient descent. The [DRC agent](deluca/agents/_drc.py) implements both the policy and the update.

With $K=0$, first subtract $Cz_t$ from the current observation $y_t$. Use this natural observation and the preceding `m - 1` observations to choose $u_t$. Only then advance $z_{t+1}=Az_t+Bu_t$. The gradient recomputes the past controls with the current policy. By default this replay includes up to 50 past transitions.

For a stable system with a fixed quadratic cost and horizon $T$, the following settings give Algorithm 9 with a Frobenius ball of radius $R$, step $\eta$ and lags $0,\ldots,L$.

```python
from deluca.agents import DRC

controller = DRC(A, B, C=C, m=L + 1, h=max(1, T - 1), RM=R, lr_scale=eta, decay=False)
```

Here `m` counts policy coefficients and `h` sets the replay length. The [full replay test](tests/agents/test_controller_math.py) compares each action and projected update with an independent calculation on a partially observed system. Finite replay, baseline feedback and adaptive steps change the algorithm, so the book’s guarantee does not automatically apply to the defaults.

### Step sizes for GPC and DRC

Let $g_t$ be the gradient of the surrogate loss with respect to all policy coefficients. Both controllers use a single AdaGrad-Norm step before any projection.

$$
\eta_t = \frac{\alpha}{\max\{10^{-8},\sqrt{\sum_{s=1}^t \|g_s\|_F^2}\}}.
$$

| Argument | Step on round $t$, starting at 1 | GPC scale | DRC scale |
| --- | --- | ---: | ---: |
| Omit `decay` or pass `None` | AdaGrad-Norm | 0.03 | 0.01 |
| `decay=True` | $\alpha/t$ | 0.005 | 0.01 |
| `decay=False` | $\alpha$ | 0.005 | 0.01 |

`lr_scale` overrides $\alpha$ and also sets the random initialization scale in DRC. GPC’s `start_time` offsets the inverse-time counter. The [step tests](tests/agents/test_step_sizes.py) check a zero gradient, accumulation, projection, both legacy schedules and disturbance scaling.

For a linear system started at zero with quadratic costs, multiplying all disturbances by ten multiplies the surrogate gradients at a fixed policy by 100. AdaGrad-Norm cancels this factor when the denominator exceeds its numerical floor. The legacy schedules can give very large costs for **both** controllers and nonfinite values for GPC.

```sh
python scripts/check_drc.py
python scripts/check_steps.py
python scripts/check_steps.py --holdout
```

The [ten-state experiment](scripts/check_steps.py) draws Gaussian matrices $A,B$, rescales $A$ to spectral radius 0.9 and uses three inputs. Every controller faces the same disturbances for 1,000 steps, including startup. The first 32 systems (seeds 0–31) were used to choose the GPC multiplier. This run also tests negative correlation and a smaller input matrix.

The table gives the median of the 32 **per-system** cost ratios on fresh seeds 32–63. DRC starts without feedback, so its reference is zero input. GPC starts at the LQR gain, so its reference is LQR. The disturbances are white Gaussian noise or a stationary Gaussian AR(1) process with correlation 0.9. Each pair of columns gives the marginal standard deviation.

| Controller | Noise | Previous, 1 | Previous, 10 | AdaGrad-Norm, 1 | AdaGrad-Norm, 10 |
| --- | --- | ---: | ---: | ---: | ---: |
| DRC / zero | White | 18.035 | 37.962 | 0.850 | 0.850 |
| DRC / zero | Correlated | 68.598 | 186.860 | 0.677 | 0.677 |
| GPC / LQR | White | 1.026 | All nonfinite | 1.008 | 1.008 |
| GPC / LQR | Correlated | 0.811 | All nonfinite | 0.798 | 0.798 |

The new defaults stayed finite in all runs. The script checks that scaling the noise by ten scales each default controller’s mean cost by 100 within 0.1%. These experiments do not establish stability for other systems. Check the baseline gain, step multiplier and projection radius for your application.

## Adaptive and bandit control

### Adaptive

[Adaptive](deluca/agents/_adaptive.py) first evaluates all live experts on the same round. For each current weight $p_i$ and surrogate loss $\ell_i$, it computes

$$
q_i=p_i\exp[-\eta(\ell_i-\min_j\ell_j)]
$$

and divides by the largest $q_i$ before clipping. Subtracting the minimum keeps the best expert's exponential equal to one. Normalizing before clipping lets even an expert at the floor take the lead. Otherwise a large common loss can push every weight to the floor and the deterministic tie-break selects the oldest live expert. The [weight tests](tests/agents/test_adaptive_weights.py) check both cases. This update is invariant to adding a common loss. Multiplying the loss differences still changes how sharply the learner reacts.

Run `python scripts/check_adaptive.py` to reproduce the [switching example](examples/agents/Adaptive%20Test.ipynb) at seed 12. The table shows mean realized cost over rounds 300–599, after the switch, and counts rounds in which all live experts tied. The mixed trace alternates every 150 rounds between Gaussian and sinusoidal disturbances. The multiplier scales the entire trace.

| Noise | Scale | Previous cost | Current cost | Ties before | Ties now |
| --- | ---: | ---: | ---: | ---: | ---: |
| Gaussian | 1× | 0.48502 | 0.51427 | 0 | 0 |
| Gaussian | 10× | 85.78496 | 58.25496 | 139 | 0 |
| Mixed | 1× | 0.78966 | 0.75212 | 0 | 0 |
| Mixed | 10× | 129.40539 | 71.75158 | 213 | 0 |

At 10× noise, cost fell by 32% and 45%. At the original scale, Gaussian cost rose by 6% on this seed. Eliminating artificial ties does not guarantee lower cost on every sequence.

### Bandit perturbation control

[BPC](deluca/agents/_bpc.py) applies AdaGrad-Norm to the delayed bandit estimate when it leaves the queue. It uses multiplier 0.01 by default. `decay=False` restores the previous constant step of 0.005 and `decay=True` uses $0.005/(\mathrm{start\_time}+t+1)^{3/4}$ with $t$ starting at zero. `lr_scale` overrides either multiplier. The [tests](tests/agents/test_bpc_steps.py) check delay, projection, rescaling and both feedback conventions.

Run `python scripts/check_bpc.py` for seeds 0–127 and `python scripts/check_bpc.py --holdout` for seeds 128–255. On the [two-state plant](examples/agents/BPC%20test.ipynb), each policy starts at zero state with the LQR gain and runs 1,000 rounds. All BPC variants share the same perturbation directions. Each column reports the median of paired cumulative cost ratios to LQR on the holdout seeds.

| BPC setting | Standard Gaussian | Sine |
| --- | ---: | ---: |
| Previous constant step | 1.5318 | 1.3825 |
| AdaGrad-Norm | 1.0012 | 1.0009 |
| Exploration alone, `lr_scale=0` | 1.0000 | 1.0001 |

Increasing disturbance amplitude tenfold multiplies the cost of the adaptive step by 100 within relative tolerance $10^{-4}$. The new default avoids much of the old fixed step's excess cost. Exploration alone also stays close to LQR. This comparison gives little evidence that the learned correction improves on LQR.

## ICML tutorials

The [online control](examples/tutorials/online-control.ipynb) and [controller verification](examples/tutorials/controller-verification.ipynb) notebooks adapt the [2021 source](https://github.com/google/nsc-tutorial/tree/cf12f837ed8072c55b4c3c802ab8720fe04e2061) under its [MIT license](examples/tutorials/LICENSE). Both derive their gradients by the chain rule and implement the backward pass in NumPy. The [tests](tests/tutorials/test_icml_gradients.py) compare those gradients to JAX differentiation of the original objectives with unequal memory and replay lengths. The notebook runner generates the interactive replays without an external video encoder.

Both score $x^\top Qx+u^\top Ru$. The original used the dynamics matrix $A$ in place of $Q$. GPC's final replay action now uses the latest disturbance and includes the same bias as the executed policy. This teaching variant retains a warm-up and task-specific constant steps. In the online control notebook, mean costs at the default settings are 4.91 for GPC versus 29.39 for LQR on constant disturbances, and 4.55 versus 14.39 on a sinusoid.

The verification example updates a disturbance generator by projected gradient ascent with separate history and replay lengths. It is a teaching heuristic. Each controller induces its own disturbance sequence. Check disturbance energy alongside cost before interpreting the results.

## Spectral prediction and control

Start with the [spectral filtering notebook](examples/agents/spectral_filtering.ipynb) to predict a signal with two time scales. The [OSC notebook](examples/agents/online_spectral_control.ipynb) approximates a decaying mode and the [DSC notebook](examples/agents/double_spectral_control.ipynb) reconstructs a noisy observation on the same two-state plant. The [tutorial tests](tests/tutorials/) compare NumPy predictions, actions, costs and learned weights with the JAX agents. They also check that composing the two scalar DSC filters by convolution gives the same trajectory as applying the two banks in sequence.

The separate [JAX comparison notebook](examples/agents/spectral_methods.ipynb) shows predictions and paired control costs across 16 six-state plants. Reproduce the comparison from the checkout root.

```sh
python scripts/check_spectral.py
python scripts/check_spectral.py --holdout
```

### What is filtered?

The [filter banks](deluca/agents/_spectral.py) use the leading eigenvectors of two different Hankel matrices. Each eigenvector is multiplied by the fourth root of its eigenvalue. With one-based indices and $s=i+j$, prediction uses $2/(s^3-s)$ and control uses $(1-\gamma)^{s-1}/(s-1)$. We compute the eigendecomposition in double precision and use dense convolutions, with the newest entry first and zeros for missing history.

- [SpectralFiltering](deluca/agents/_spectral_filtering.py) follows [Hazan, Singh and Zhang, Algorithm 1](https://arxiv.org/pdf/1711.00946#page=5). The feature vector contains `h` filtered sums of $x_{t-1},\ldots,x_{t-m}$, then $x_{t-1},x_t,y_{t-1}$. The update uses the gradient $2(\hat y_t-y_t)f_t^\top$ of the squared loss in line 7. Line 8 prints the opposite sign. Both `predict(x)` and `update(x, y)` return the prediction before learning. Only `update` advances the history. Use `m=T` for the horizon-sized bank.
- [Online Spectral Control (OSC)](https://arxiv.org/abs/2504.03952), Algorithm 1, filters $w_{t-1},\ldots,w_{t-m}$, where $w_{t-1}=x_t-Ax_{t-1}-Bu_{t-1}$. As in GPC, a nonzero initial state counts as $w_{-1}$.
- [Double Spectral Control (DSC)](https://arxiv.org/abs/2505.20943), Algorithm 1, uses the observation under baseline feedback alone. Following Appendix A and equation (21), the first bank includes lags 0 through `m`, and the second uses lags 1 through `learning_m` of the lifted sequence. Each stage also passes its current input through directly. Here `h` and `learning_h` count the actual filters, so the policy learns `(h + 1) * (learning_h + 1)` matrix blocks.

### Timing and gradients

[Both controllers](deluca/agents/_spectral_control.py) take a known plant and use $u_t=-Ky_t+Mf_t$ with features $f_t$ independent of the learned weights. OSC uses $C=I$. The papers use $K=0$. Supply a stabilizing gain if the open-loop system is unstable. The margin `gamma` shapes the filters and does not stabilize a plant.

Let $F=A-BKC$ and start at $z_0=0$. Compute $y_t^K=y_t-Cz_t$ **before** choosing $u_t$, then advance $z_{t+1}=Fz_t+B(u_t+Ky_t)$. If an actuator changes the proposed action, call `get_action(y)` and then `update(y, applied_u)` instead of `controller(y)`. A per-round `cost_fn` can be supplied to `update` after acting. It takes column vectors and returns a scalar.

Each round differentiates the cost of using today's weights for all earlier corrections as well as the current one. The hypothetical observation is

$$
y_t(M)=y_t^K+C\sum_{i=0}^{t-1} F^{t-1-i} B M f_i .
$$

With `replay=None`, the default, a running tensor of state derivatives accumulates this linear map exactly in space independent of elapsed time. Setting `replay=r` keeps just the last $r$ corrections. The baseline-only observation remains exact in both cases.

The three agents start at zero and use AdaGrad-Norm with Frobenius projection. Default multipliers are 0.1 for prediction, 0.03 for OSC and 0.01 for DSC. Radii are 10, 1 and 1 respectively. Use `decay=False` for constant-step projected gradient descent. These practical choices and the use of dense convolutions limit what can be inferred about the papers' regret and runtime bounds.

The [prediction tests](tests/agents/test_spectral_filtering.py) compare predictions and updates with explicit sums. The [control tests](tests/agents/test_spectral_control.py) compare gradients with finite differences through an independent plant simulation, including noisy partial observations, external actions, baseline feedback and both replay modes. They also check JAX scans, projection and tenfold disturbance scaling.

### Paired experiments

The [script](scripts/check_spectral.py) uses seeds 0–15 by default. These tables use `--holdout`, seeds 16–31, and all 1,000 rounds, including startup. For each ratio, first divide cumulative losses **within each seed** and then take the median. A ratio below one favors the numerator.

**Prediction.** Two modes with decay factors 0.98 and 0.5 receive the same independent standard Gaussian input at each step. Their difference is the target, so the current input cancels. The direct-only learner has the same optimizer and three direct terms with the filter bank set to zero.

| Predictor | Median per-sequence MSE |
| --- | ---: |
| Zero | 20.748 |
| Repeat the previous output | 0.3021 |
| Direct terms only | 0.1420 |
| SpectralFiltering, 6 filters over 32 lags | 0.0919 |

The spectral predictor beat the direct-only learner on all 16 sequences. The median paired MSE ratio was 0.646.

**Control.** Each six-state plant has random orthogonal eigenvectors, eigenvalues evenly spaced from 0.2 to 0.9, and two inputs with independent Gaussian coefficients of variance $1/6$. Start at zero and charge $\|y_t\|^2+\|u_t\|^2$ before the next disturbance. Each controller runs its own trajectory with the same white noise or stationary AR(1) noise of correlation 0.9 and unit marginal variance.

All learned corrections start at zero, including DRC, and have radius one. OSC and GPC use 24 disturbances and step multiplier 0.03. DSC and DRC use 25 observation lags including the current one and multiplier 0.01. Both DSC stages use three filters with memory 12. The spectral controllers use $\gamma=0.1$ and exact replay. GPC and DRC use 96 replay steps to reduce truncation effects on these plants ($0.9^{96}<0.00005$). GPC restarts its simulated state at zero, while DRC truncates the response to corrections.

| Full state, cost relative to LQR | Learned scalars | White | Correlated |
| --- | ---: | ---: | ---: |
| Zero action | 0 | 1.2224 | 1.7806 |
| LQR | 0 | 1.0000 | 1.0000 |
| GPC with zero gain | 288 | 1.1448 | 1.3394 |
| OSC with zero gain | 48 | 1.1027 | 1.2519 |
| GPC + LQR | 288 | 1.0019 | 0.9700 |
| OSC + LQR | 48 | 1.0014 | 0.9535 |
| DRC | 300 | 1.1475 | 1.2948 |
| DSC | 192 | 1.1472 | 1.3178 |

With zero baseline, OSC beat GPC on all 16 plants under both noise models. Neither beat LQR. Adding OSC to LQR helped on all 16 correlated runs and none of the white-noise runs. LQR here uses a fixed state gain computed without a model of the noise correlations.

| First three coordinates observed and scored, cost relative to zero action | Learned scalars | White | Correlated |
| --- | ---: | ---: | ---: |
| DRC | 150 | 0.9172 | 0.6637 |
| DSC | 96 | 0.9155 | 0.6704 |

The [notebook](examples/agents/spectral_methods.ipynb) also compares DSC directly with DRC. Median paired DSC/DRC ratios were 0.996 and 0.982 under partial observation and 1.009 and 1.020 under full observation. Small differences change direction across settings. These coefficient counts exclude the fixed gain, filters and replay state. The experiment measures cost on one family of stable systems and gives no general ranking.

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
