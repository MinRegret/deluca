"""Compare BPC step sizes with LQR and exploration alone on the two-state example."""

import argparse
from functools import partial

import jax
import jax.numpy as jnp
import numpy as np

from deluca.agents import BPC, LQR


@jax.jit
@partial(jax.vmap, in_axes=(None, None, None, 0, 0))
def costs(A, B, K, noise, seed):
    def run(policy):
        def step(carry, w):
            agent, x = carry
            u = -K @ x if agent is None else agent.get_action(x)
            cost = x @ x + u @ u
            if agent is not None:
                agent.update(x, u, cost)
            return (agent, A @ x + B @ u + w), cost

        return jax.lax.scan(step, (policy, jnp.zeros(A.shape[0])), noise)[1].mean()

    # All BPC variants explore with exactly the same random directions.
    return {
        "LQR": run(None),
        "Constant": run(BPC(A, B, K=K, seed=seed, decay=False)),
        "Explore only": run(BPC(A, B, K=K, seed=seed, lr_scale=0.)),
        "AdaGrad-Norm": run(BPC(A, B, K=K, seed=seed)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Use seeds 128–255.")
    seeds = np.arange(128) + (128 if parser.parse_args().holdout else 0)
    A, B = jnp.array([[.8, .5], [0., .8]]), jnp.array([[0.], [.8]])
    K = LQR(A, B).K
    gaussian = np.stack([np.random.default_rng(s).normal(size=(1000, 2)) for s in seeds])
    sine = jnp.broadcast_to(jnp.sin(jnp.arange(1000)[:, None]), gaussian.shape)
    print(f"Seeds {seeds[0]}–{seeds[-1]}, 1,000 rounds. Paired cost ratios to LQR.")
    print(f"{'Noise':9} {'Scale':>5} {'Method':14} {'Median':>8} {'95th pct':>9}")
    for kind, noise in [("Gaussian", gaussian), ("Sine", sine)]:
        for scale in (1, 10):
            runs = costs(A, B, K, scale * noise, seeds)
            for name, values in runs.items():
                if not np.isfinite(values).all():
                    raise FloatingPointError(f"Nonfinite cost for {name}")
                if scale == 10 and name != "Constant":
                    np.testing.assert_allclose(values / 100, unit[name], rtol=1e-4)
                ratio = np.asarray(values / runs["LQR"])
                print(f"{kind:9} {scale:5} {name:14} {np.median(ratio):8.4f} "
                      f"{np.quantile(ratio, .95):9.4f}")
            if scale == 1:
                unit = runs


if __name__ == "__main__":
    main()
