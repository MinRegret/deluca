"""Compare Adaptive weight updates on the switching example in Adaptive Test.ipynb."""

import jax.numpy as jnp
import numpy as np

from deluca.agents import Adaptive, GPC


class PreviousAdaptive(Adaptive):
    def _updated_weights(self, weights, losses):
        return np.clip(weights * np.exp(-self.eta * losses), self.eps, self.inf)


def evaluate(cls, noise):
    """Report mean realized cost and rounds with a tie among all experts after the switch."""
    before = jnp.array([[1., .5], [0., 1.]]), jnp.array([[0.], [1.2]])
    after = jnp.array([[1., 1.5], [0., 1.]]), jnp.array([[0.], [.9]])
    policy = cls(len(noise), GPC, *before)
    x = jnp.zeros((2, 1))
    costs, ties = [], 0
    for t, w in enumerate(noise):
        switched = t >= len(noise) // 2
        A, B = after if switched else before
        live = policy.weights[policy.alive]
        if switched and len(live) > 1 and np.ptp(live) == 0:
            ties += 1
        u = policy(x, A, B)
        if switched:
            costs.append(float(jnp.sum(x**2) + jnp.sum(u**2)))
        x = A @ x + B @ u + w
    if not np.isfinite(costs).all():
        raise FloatingPointError(f"Nonfinite cost for {cls.__name__}")
    return np.mean(costs), ties


def main():
    t = np.arange(600)[:, None, None]
    noise = np.random.default_rng(12).normal(0, .2, size=(600, 2, 1))
    mixed = np.where(t % 300 < 150, noise, .4 * np.sin(t))
    print("Rounds 300–599, seed 12")
    print("Noise     Scale   Previous     Current   Previous ties   Current ties")
    for label, trace in [("Gaussian", noise), ("Mixed", mixed)]:
        for scale in (1, 10):
            old, old_ties = evaluate(PreviousAdaptive, scale * trace)
            new, new_ties = evaluate(Adaptive, scale * trace)
            print(f"{label:8} {scale:6} {old:10.5f} {new:11.5f} {old_ties:15} {new_ties:14}")


if __name__ == "__main__":
    main()
