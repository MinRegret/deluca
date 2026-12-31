"""Compare AdaGrad-Norm and the previous schedules on stable linear systems."""
import argparse

import numpy as np
from scipy.signal import lfilter

from deluca.agents import DRC, GPC, LQR

if __package__:
    from .check_drc import rollout
else:
    from check_drc import rollout


def systems(seeds):
    rows = []
    for seed in seeds:
        rng = np.random.default_rng(seed)
        A = rng.normal(size=(10, 10))
        A *= .9 / np.max(np.abs(np.linalg.eigvals(A)))
        B = rng.normal(size=(10, 3))
        noise = rng.normal(size=(1000, 10, 1))
        rows.append((A, B, noise))
    return [np.stack(col) for col in zip(*rows)]


def costs(A, B, K, noise):
    """Pair policies on each plant with the same disturbances and zero initial state."""
    rows = []
    for a, b, gain, disturbances in zip(A, B, K, noise, strict=True):
        x0 = np.zeros_like(disturbances[0])
        policies = {
            "Zero": lambda x: np.zeros((b.shape[1], 1)),
            "LQR": lambda x: -gain @ x,
            "DRC old": DRC(a, b, decay=True),
            "DRC": DRC(a, b),
            "GPC old": GPC(a, b, K=gain, decay=True),
            "GPC": GPC(a, b, K=gain),
        }
        rows.append({name: rollout(policy, a, b, x0, disturbances)[1]
                     for name, policy in policies.items()})
    return {name: np.stack([row[name] for row in rows]) for name in rows[0]}


def compare(A, B, K, noise):
    print(f"{'SD':>3} {'policy':<8} {'vs':<5} {'median cost':>12} "
          f"{'median ratio':>13} {'nonfinite':>10} {'wins':>6}")
    references = {"Zero": "Zero", "LQR": "LQR", "DRC old": "Zero",
                  "DRC": "Zero", "GPC old": "LQR", "GPC": "LQR"}
    unit = {}
    for sigma in (1, 10):
        runs = costs(A, B, K, sigma * noise)
        means = {k: np.asarray(v, dtype=float).mean(axis=1) for k, v in runs.items()}
        for label, ref in references.items():
            v, baseline = means[label], means[ref]
            failed = (~np.isfinite(v)).sum()
            if label in ("DRC", "GPC", "Zero", "LQR"):
                if failed:
                    raise FloatingPointError(f"Nonfinite cost for {label} at SD {sigma}")
                # With x0 = 0 the quadratic cost should scale as sigma squared.
                if sigma == 1:
                    unit[label] = v
                else:
                    np.testing.assert_allclose(v / sigma**2, unit[label], rtol=1e-3)
            # Failed legacy runs count as infinite cost.
            v = np.where(np.isfinite(v), v, np.inf)
            print(f"{sigma:3} {label:<8} {ref:<5} {np.median(v):12.6g} "
                  f"{np.median(v / baseline):13.6g} {failed:10} {(v < baseline).sum():6}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Use seeds 32–63 instead of 0–31.")
    holdout = parser.parse_args().holdout
    seeds = range(32, 64) if holdout else range(32)
    A, B, W = systems(seeds)
    settings = [(1., 0.), (1., .9)]
    if not holdout:
        settings.extend([(1., -.9), (1. / np.sqrt(10), 0.)])
    for scale, rho in settings:
        print(f"\nSeeds {seeds.start}–{seeds.stop - 1}, B scale {scale:.4g}, AR(1) {rho}")
        b = scale * B
        K = np.stack([LQR(a, b0).K for a, b0 in zip(A, b)])
        w = W.copy()
        if rho:
            # Keep the initial sample and all subsequent marginal variances at one.
            w[:, 1:] *= np.sqrt(1 - rho**2)
            w = lfilter([1], [1, -rho], w, axis=1)
        compare(A, b, K, w)


if __name__ == "__main__":
    main()
