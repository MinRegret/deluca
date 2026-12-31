"""Compare spectral prediction and control on paired trajectories, including startup."""

import argparse

import numpy as np
from scipy.signal import lfilter

from deluca.agents import DRC, DSC, GPC, LQR, OSC, Zero
from deluca.predictors import SpectralFiltering


def prediction_losses(inputs):
    """Predict the difference of two modes driven by the same scalar input."""
    modes = np.array([.98, .5])
    y = np.empty(inputs.shape[:2])
    predicted, short = np.empty_like(y), np.empty_like(y)
    for i, stream in enumerate(inputs):
        learner = SpectralFiltering(1, 1)
        # Same optimizer and direct terms x[t], x[t-1], y[t-1].
        direct = SpectralFiltering(1, 1)
        direct.filters = np.zeros_like(direct.filters)
        state = np.zeros(2)
        for t, x in enumerate(stream):
            state = modes * state + x
            target = state[:1] - state[1:]  # The current input cancels.
            y[i, t] = target[0]
            # Both updates return predictions made before observing the target.
            predicted[i, t] = learner.update(x, target)[0]
            short[i, t] = direct.update(x, target)[0]

    last = np.zeros_like(y)
    last[:, 1:] = y[:, :-1]
    return {
        "Zero": y**2,
        "Persistence": (y - last)**2,
        "Direct only": (y - short)**2,
        "SpectralFiltering": (y - predicted)**2,
    }


def _plant_costs(A, B, K, noise):
    """Simulate a fresh trajectory for every policy on this plant.

    OSC and DSC retain exact state sensitivities. GPC and DRC replay 96
    transitions to limit truncation effects on these plants (.9**96 < .00005).
    """
    def run(C, agent):
        costs = np.empty(len(noise))
        x = np.zeros(A.shape[0])
        for t, w in enumerate(noise):
            y = C @ x
            u = agent(y)
            costs[t] = y @ y + u @ u
            x = A @ x + B @ u + w
        return costs

    def output_feedback(C):
        # Both span lags 0..24. DSC learns 4 x 4 blocks versus DRC's 25.
        drc = DRC(A, B, C=C, m=25, h=96)
        drc.M = np.zeros_like(drc.M)  # Match DSC's zero initialization.
        return {
            "Zero": run(C, Zero((B.shape[1],))),
            "DRC": run(C, drc),
            "DSC": run(C, DSC(A, B, C=C, m=12, h=3)),
        }

    identity = np.eye(A.shape[0])
    full = output_feedback(identity)
    full["LQR"] = run(identity, lambda x: -K @ x)
    # OSC fits 4 blocks over the same 24 disturbances as GPC's 24 blocks.
    for suffix, gain in [("", np.zeros_like(K)), (" + LQR", K)]:
        full["GPC" + suffix] = run(identity, GPC(A, B, K=gain, H=24, HH=96, radius=1.))
        full["OSC" + suffix] = run(identity, OSC(A, B, K=gain, m=24, h=4))
    return full, output_feedback(identity[:3])


def control_costs(A, B, K, noise):
    """Stack per-plant loss traces by method, keeping observations separate."""
    def stack(rows):
        return {name: np.stack([row[name] for row in rows]) for name in rows[0]}

    pairs = [_plant_costs(a, b, gain, w) for a, b, gain, w in zip(A, B, K, noise, strict=True)]
    full, partial = zip(*pairs)
    return stack(full), stack(partial)


def experiments(seeds=range(16), horizon=1000):
    """Return loss arrays indexed by experiment, method, then seed and round.

    Each seed gives a symmetric plant with eigenvalues .2 through .9, a
    Gaussian B scaled by the square root of the state dimension, Gaussian
    innovations, and independent standard Gaussian inputs for prediction.
    Partial observation exposes and scores only the first three coordinates.
    """
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        Q, _ = np.linalg.qr(rng.normal(size=(6, 6)))
        A = (Q * np.linspace(.2, .9, 6)) @ Q.T
        B = rng.normal(size=(6, 2)) / np.sqrt(6)
        rows.append((A, B, rng.normal(size=(horizon, 6)), rng.normal(size=(horizon, 1))))
    A, B, white, inputs = [np.stack(v) for v in zip(*rows)]
    K = np.stack([LQR(a, b).K for a, b in zip(A, B)])

    # A stationary AR(1) process with the same innovations and unit marginal variance.
    rho = .9
    correlated = white.copy()
    correlated[:, 1:] *= np.sqrt(1 - rho**2)
    correlated = lfilter([1], [1, -rho], correlated, axis=1)

    results = {"Prediction": prediction_losses(inputs)}
    for name, noise in [("white", white), ("correlated", correlated)]:
        full, partial = control_costs(A, B, K, noise)
        results["Full / " + name] = full
        results["Partial / " + name] = partial

    for experiment, arrays in results.items():
        methods = {k: np.asarray(v, dtype=float) for k, v in arrays.items()}
        results[experiment] = methods
        for name, losses in methods.items():
            if not np.isfinite(losses).all():
                raise FloatingPointError(f"Nonfinite loss in {experiment}, {name}")
            # Both tasks start with zero output or state. The first gradient
            # is zero, so learned terms cannot affect the first two rounds.
            initial = "LQR" if name.endswith("LQR") else "Zero"
            np.testing.assert_allclose(losses[:, :2], methods[initial][:, :2], rtol=1e-5)
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Run seeds 16–31.")
    seeds = range(16, 32) if parser.parse_args().holdout else range(16)
    print(f"Seeds {seeds.start}–{seeds.stop - 1}, 1,000 rounds including startup")
    for task, methods in experiments(seeds).items():
        reference = "LQR" if "LQR" in methods else "Zero"
        if task == "Prediction":
            reference = "Persistence"
        means = {name: values.mean(axis=1) for name, values in methods.items()}
        baseline = means[reference]
        print(f"\n{task} ({len(baseline)} seeds). Median of per-seed means and ratios")
        print(f"{'Method':20} {'Loss':>10} {'vs ' + reference:>16} {'Wins':>6}")
        for name, mean in sorted(means.items()):
            print(f"{name:20} {np.median(mean):10.5g} {np.median(mean / baseline):16.5g} "
                  f"{(mean < baseline).sum():6}")


if __name__ == "__main__":
    main()
