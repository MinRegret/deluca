"""Compare BPC step sizes with LQR and exploration alone on the two-state example."""

import argparse

import numpy as np

from deluca.agents import BPC, LQR


def costs(A, B, K, noise, seed):
    """Return the average cost of each controller on each paired trial."""
    rows = []
    for trial, disturbances in zip(seed, noise, strict=True):
        # Noise and exploration need distinct random streams. Keep the
        # direction sequence identical across all three BPC variants.
        direction_seed = int(np.random.SeedSequence([trial, 1]).generate_state(1)[0])
        policies = {
            "LQR": None,
            "Constant": BPC(A, B, K=K, seed=direction_seed, decay=False),
            "Explore only": BPC(A, B, K=K, seed=direction_seed, lr_scale=0.),
            "AdaGrad-Norm": BPC(A, B, K=K, seed=direction_seed),
        }
        row = {}
        for name, agent in policies.items():
            x = np.zeros(A.shape[0])
            total = 0.
            for w in disturbances:
                u = -K @ x if agent is None else agent.get_action(x)
                cost = x @ x + u @ u
                if agent is not None:
                    agent.update(x, u, cost)
                total += cost
                x = A @ x + B @ u + w
            row[name] = total / len(disturbances)
        rows.append(row)
    return {name: np.array([row[name] for row in rows]) for name in rows[0]}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Use seeds 128–255.")
    seeds = np.arange(128) + (128 if parser.parse_args().holdout else 0)
    A, B = np.array([[.8, .5], [0., .8]]), np.array([[0.], [.8]])
    K = LQR(A, B).K
    gaussian = np.stack([np.random.default_rng(s).normal(size=(1000, 2)) for s in seeds])
    sine = np.broadcast_to(np.sin(np.arange(1000)[:, None]), gaussian.shape)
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
