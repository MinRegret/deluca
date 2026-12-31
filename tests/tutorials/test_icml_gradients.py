"""Check the explicit ICML tutorial gradients against numerical derivatives."""

import numpy as np
import pytest

from deluca.core import jacobian
from tests.tutorials import definitions


ONLINE = "tutorials/online-control.ipynb"
VERIFICATION = "tutorials/controller-verification.ipynb"


@pytest.mark.parametrize("path", [ONLINE, VERIFICATION])
def test_gpc_gradient(path):
    ns = definitions(path)
    A, B, K = ns["A"], ns["B"], ns["K"]
    Q = ns["Q"] = np.array([[1.5, .25], [.25, 1.]])
    R = ns["R"] = np.array([[.7]])
    rng = np.random.default_rng(42)
    m, H = 2, 4
    W = rng.normal(size=(H + m, 2))
    M = rng.normal(size=(1, 2 * m + 1))

    def loss(matrix):
        def action(y, history):
            return -K @ y + matrix[:, :-1] @ history.ravel() + matrix[:, -1]

        y = np.zeros(2)
        for h in range(H):
            y = A @ y + B @ action(y, W[h:h + m]) + W[h + m]
        u = action(y, W[-m:])
        return y @ Q @ y + u @ R @ u

    expected, derivative = loss(M), jacobian(loss, M)
    actual, grad = ns["proxy"](M, W)
    np.testing.assert_allclose(actual, expected, rtol=2e-6)
    np.testing.assert_allclose(grad, derivative, atol=2e-6, rtol=2e-6)


def test_disturbance_gradient():
    ns = definitions(VERIFICATION)
    A, B = ns["A"], ns["B"]
    Q = ns["Q"] = np.array([[2., .4], [.4, 1.]])
    rng = np.random.default_rng(12)
    m, H = 4, 3
    commands = rng.normal(size=(H + m, 1))
    E = rng.normal(size=(2, m))
    bias, initial = rng.normal(size=(2, 2))

    def stress(matrix, offset):
        x = initial
        for h in range(H):
            w = matrix @ commands[h:h + m].ravel() + offset
            x = A @ x + B @ commands[h + m] + w
        return x @ Q @ x

    expected = stress(E, bias)
    dE = jacobian(lambda matrix: stress(matrix, bias), E)
    db = jacobian(lambda offset: stress(E, offset), bias)
    actual, grad_E, grad_bias = ns["stress"](E, bias, commands, initial)
    np.testing.assert_allclose(actual, expected, rtol=2e-6)
    np.testing.assert_allclose(grad_E, dE, atol=2e-6, rtol=2e-6)
    np.testing.assert_allclose(grad_bias, db, atol=2e-6, rtol=2e-6)


def test_tutorial_costs():
    # Mean costs over the 100 rounds of the original examples.
    ns = definitions(ONLINE)
    W = np.ones((ns["T"], ns["n"]))
    sine = W * np.sin(8 * np.pi * np.arange(ns["T"])[:, None] / ns["T"])
    for noise, reference in [(W, 4.9055305), (sine, 4.5485385)]:
        *_, costs = ns["simulate"](ns["gpc"](.01), noise)
        np.testing.assert_allclose(costs.mean(), reference, rtol=1e-6)

    ns = definitions(VERIFICATION)
    *_, costs = ns["simulate"](ns["gpc"](.001), ns["verifier"]())
    np.testing.assert_allclose(costs.mean(), 36.615037, rtol=1e-6)
