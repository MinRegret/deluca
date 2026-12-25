"""Reproduce the disturbance-response checks in VALIDATION.md on CPU."""
import jax
import jax.numpy as jnp
import numpy as np

from deluca.agents import DRC, LQR
from deluca.envs import LDS


def rollout(policy, A, B, x0, disturbances):
    def step(carry, w):
        controller, x = carry
        u = controller(x)
        cost = jnp.sum(x**2) + jnp.sum(u**2)
        return (controller, A @ x + B @ u + w), (x, cost)

    return jax.lax.scan(step, (policy, x0), disturbances)[1]


def main():
    # Keep the same explicit parameters on both sides of the feedback fix.
    one = jnp.eye(1)
    plant = 1.2 * one
    controller = DRC(plant, one, K=.7 * one, m=1, h=10, lr_scale=.03, RM=1)
    states, _ = rollout(controller, plant, one, one, jnp.zeros((250, 1, 1)))
    print("Feedback example: x[100] =", float(states[100, 0, 0]),
          "all finite =", bool(jnp.isfinite(states).all()))

    A = jnp.array([[.8, .5], [0., .8]])
    B = jnp.array([[0.], [.8]])
    starts = jnp.stack([LDS(2, 1, A, B, seed=s).state for s in range(250)])
    noise = .5 * jnp.sin(jnp.arange(100))[:, None, None]  # shared by both coordinates
    lqr = LQR(A, B)
    policies = {
        "LQR": lqr,
        "DRC, previous step and radius": DRC(A, B, lr_scale=.03, RM=1000),
        "DRC, new step only": DRC(A, B, lr_scale=.01, RM=1000),
        "DRC, defaults": DRC(A, B),
        "DRC + LQR, defaults": DRC(A, B, K=lqr.K),
    }
    for label, policy in policies.items():
        costs = jax.vmap(lambda x: rollout(policy, A, B, x, noise)[1])(starts)
        means = np.asarray(costs, dtype=float).mean(axis=1)
        for seeds in (slice(0, 50), slice(50, 250)):
            v = means[seeds]
            print(f"{label}, seeds {seeds.start}-{seeds.stop - 1}: "
                  f"mean {v.mean():.6g}, max {v.max():.6g}, above 100: {(v > 100).sum()}")


if __name__ == "__main__":
    main()
