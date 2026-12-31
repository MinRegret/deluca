"""One-step prediction on paired, seeded sequences. Run from a DeLuca checkout."""

import argparse

import numpy as np

from deluca.predictors import KalmanFilter, OnlineRegression, Preconditioned, SpectralFiltering


FAMILIES = ("Positive", "Mixed", "Rotation", "Long memory")


def plant(family):
    """Known to the simulator and Kalman filter only. One input and one sensor."""
    if family == "Positive":
        A = np.diag([.98, .88, .7, .45])
    elif family == "Mixed":
        A = np.diag([.98, -.88, .7, -.45])
    elif family == "Rotation":
        A = np.array([[0., -.95], [.95, 0.]])
    elif family == "Long memory":
        A = np.diag(1 - np.geomspace(.001, .5, 100))
    else:
        raise ValueError(f"Unknown plant {family}")
    n = len(A)
    B = np.ones((n, 1)) / np.sqrt(n)
    C = B.T.copy()
    # Fix the scale before drawing data, using the first 1,000 impulse coefficients.
    impulse = []
    state = B[:, 0]
    for _ in range(1000):
        impulse.append(C[0] @ state)
        state = A @ state
    C /= np.linalg.norm(impulse)
    return A, B, C


def sample(family, noisy, seed, T):
    A, B, C = plant(family)
    n = len(A)
    q, r = (.03 / np.sqrt(n), .1) if noisy else (0., 0.)
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(T)
    v = r * rng.standard_normal(T)
    w = q * rng.standard_normal((T, n))
    s = np.zeros(n)
    y = np.empty(T)
    for t in range(T):
        y[t] = C[0] @ s + v[t]
        s = A @ s + B[:, 0] * x[t] + w[t]
    model = A, B, C, q*q*np.eye(n), np.array([[r*r]])
    return x, y, model


def series(seed, T):
    """A time series without external inputs. Give each learner the previous value."""
    t = np.arange(T)
    y = np.sin(.17*t) + .5*np.cos(.03*t) + .1*np.random.default_rng(seed).standard_normal(T)
    return np.r_[0., y[:-1]], y


def forecasts(x, y, model=None, degree=5, ridge=1.):
    """Score every prediction before receiving the current target."""
    result = {"Persist": np.r_[0., y[:-1]]}
    learners = {}
    if model is not None:
        learners["Kalman"] = KalmanFilter(*model)
    for name, cls, m in (("Reg", OnlineRegression, 4), ("SF", SpectralFiltering, 128)):
        for step in ("adagrad", "vaw"):
            for wrapped in (False, True):
                obj = cls(1, 1, m=m, optimizer=step, ridge=ridge)
                key = name + ("-A" if step == "adagrad" else "-V") + ("+P" if wrapped else "")
                learners[key] = Preconditioned(obj, degree) if wrapped else obj

    for key, learner in learners.items():
        result[key] = np.array([learner.update([a], [b])[0] for a, b in zip(x, y)])
        if not np.isfinite(result[key]).all():
            raise FloatingPointError(key)
    return result


def evaluate(data, degree=5, ridge=1.):
    x, y, *extra = data
    predictions = forecasts(x, y, *extra, degree=degree, ridge=ridge)
    return {k: np.mean((y - p)**2) for k, p in predictions.items()}


def experiments(seeds=range(8), T=800, degree=5, ridge=1.):
    rows = {}
    for family in FAMILIES:
        for noisy in (False, True):
            runs = [evaluate(sample(family, noisy, seed, T), degree, ridge) for seed in seeds]
            name = family + (" noisy" if noisy else " clean")
            rows[name] = {key: np.array([run[key] for run in runs]) for key in runs[0]}
    runs = [evaluate(series(seed, T), degree, ridge) for seed in seeds]
    rows["Time series"] = {k: np.array([run[k] for run in runs]) for k in runs[0]}
    return rows


def report(rows):
    keys = list(next(iter(rows.values())))
    print(" " * 18, *(f"{k:>9}" for k in keys))
    for name, values in rows.items():
        print(f"{name:18}", *(f"{np.median(values[k]):9.5f}" if k in values else "        —"
                               for k in keys))
    for name, values in rows.items():
        print(name, "SF beats Reg", *(int((values["SF-"+s] < values["Reg-"+s]).sum())
                                      for s in ("A", "V")), "SF+P beats SF",
              *(int((values["SF-"+s+"+P"] < values["SF-"+s]).sum()) for s in ("A", "V")))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--holdout", action="store_true", help="Use seeds 8 through 15.")
    parser.add_argument("--ridge", type=float, default=1.)
    parser.add_argument("--degree", type=int, default=5)
    args = parser.parse_args()
    seeds = range(8, 16) if args.holdout else range(8)
    report(experiments(seeds, degree=args.degree, ridge=args.ridge))
