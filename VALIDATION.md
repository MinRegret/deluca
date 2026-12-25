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
| Disturbance response | [Simchowitz, Singh and Hazan](https://proceedings.mlr.press/v125/simchowitz20a.html). Remove past input effects from observations. Compare the gradient against a direct rollout that recomputes the hypothetical past actions. |
| Adaptive control | [Gradu et al.](https://proceedings.mlr.press/v211/gradu23a.html). Check expert lifetimes and disturbance reconstruction when dynamics switch. DeLuca selects the highest-weight live expert deterministically. The paper's randomized MARC guarantee does not carry over. |
| iLQR | [Li and Todorov](https://www.scitepress.org/papers/2004/11439/11439.pdf) and [Tassa et al.](https://m.roboti.us/lab/papers/TassaIROS12.pdf). Check backward gains, cross derivatives, singular action curvature and a fixed initial state throughout the line search. The nominal actions replay open loop. |
| PID and stochastic policies | Check the discrete integral and difference, category indexing, stable softmax and discounted returns. |

The derivations are exercised in [controller tests](tests/agents/test_controller_math.py), [disturbance and replay tests](tests/agents/test_archive_compatibility.py) and [simulation tests](tests/test_simulation.py). Numerical agreement on these cases does not prove a general regret bound or reproduce a paper's complete evaluation.

## Reading the examples

- The linear simulator now incorporates process noise before computing the observation. The switching experiments use the same disturbance sequence for each controller.
- Pendulum and MountainCar return rewards. Their planning costs are the negatives of those rewards. The quadrotor reports a cost directly. The MountainCar notebook explicitly supplies a smooth planning cost because the goal bonus has zero derivative away from the threshold.
- The lung examples use the archived simulation parameters and, where applicable, the bundled learned weights. The loader ignores transient Torch histories and reads the stored NumPy weights. Use only trusted pickle files. These are research simulations. They have no clinical validation.
- The [renderer tests](tests/test_rendering.py) exercise RGB frames with Matplotlib's noninteractive backend. Displaying an interactive window requires a local graphical session.
