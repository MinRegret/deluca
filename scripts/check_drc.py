"""Reproduce the feedback and two-state checks in VALIDATION.md on CPU."""
import numpy as np

from deluca.agents import DRC, GPC, LQR
from deluca.envs import LDS


def rollout(policy, A, B, x0, disturbances):
    """Record the pre-action state and cost, updating this policy in place."""
    x = np.asarray(x0, dtype=float)
    states = np.empty((len(disturbances), *x.shape))
    costs = np.empty(len(disturbances))
    for t, w in enumerate(disturbances):
        states[t] = x
        u = policy(x)
        costs[t] = np.sum(x**2) + np.sum(u**2)
        x = A @ x + B @ u + w
    return states, costs


def main():
    # Keep the same explicit parameters on both sides of the feedback fix.
    one = np.eye(1)
    plant = 1.2 * one
    controller = DRC(plant, one, K=.7 * one, m=1, h=10, lr_scale=.03, RM=1, decay=True)
    states, _ = rollout(controller, plant, one, one, np.zeros((250, 1, 1)))
    print("Feedback example: x[100] =", float(states[100, 0, 0]),
          "all finite =", bool(np.isfinite(states).all()))
    np.testing.assert_allclose(states[30:], 0, atol=1e-6)

    A = np.array([[.8, .5], [0., .8]])
    B = np.array([[0.], [.8]])
    starts = np.stack([LDS(2, 1, A, B, seed=s).state for s in range(250)])
    noise = .5 * np.sin(np.arange(100))[:, None, None]  # shared by both coordinates
    lqr = LQR(A, B)
    # Each initial state gets a fresh controller with the same default seed.
    policies = {
        "LQR": lambda: lqr,
        "DRC, .03/t, radius 1000": lambda: DRC(A, B, lr_scale=.03, RM=1000, decay=True),
        "DRC, .01/t, radius 1000": lambda: DRC(A, B, lr_scale=.01, RM=1000, decay=True),
        "DRC, previous defaults": lambda: DRC(A, B, decay=True),
        "DRC, defaults": lambda: DRC(A, B),
        "DRC + LQR, defaults": lambda: DRC(A, B, K=lqr.K),
        "GPC, previous defaults": lambda: GPC(A, B, K=lqr.K, decay=True),
        "GPC, defaults": lambda: GPC(A, B, K=lqr.K),
    }
    for label, make_policy in policies.items():
        means = np.array([rollout(make_policy(), A, B, x, noise)[1].mean() for x in starts])
        if not np.isfinite(means).all():
            raise FloatingPointError(f"Nonfinite cost for {label}")
        print(f"{label}, seeds 0-249: mean {means.mean():.6g}, "
              f"max {means.max():.6g}, above 100: {(means > 100).sum()}")


if __name__ == "__main__":
    main()
