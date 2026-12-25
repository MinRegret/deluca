"""Small, independent reference problems for DeLuca controllers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import Adaptive, BPC, DRC, Deep, GPC, Hinf, ILQR, LQR, PID
from deluca.agents._ilqr import LQR as backward_pass
from deluca.agents._ilqr import iLQR_loop


def test_lqr_scalar_dare_and_stability():
    # P = 1 + P / (1 + P), K = P / (1 + P).
    one = jnp.eye(1)
    controller = LQR(one, one)
    expected = (np.sqrt(5) - 1) / 2
    np.testing.assert_allclose(controller(2 * one), -2 * expected, rtol=1e-6)
    assert abs(1 - controller.K.item()) < 1


def test_hinf_two_stage_saddle_and_retrain():
    # min_u max_w u² - 4 w² + (x+u+w)² at x=1.
    one = jnp.eye(1)
    agent = Hinf(one, one, 2, gamma=2)
    np.testing.assert_allclose(agent(one), -4 / 7, rtol=1e-6)
    np.testing.assert_allclose(agent.W[0], 1 / 7, rtol=1e-6)
    np.testing.assert_array_equal(agent(one), 0)
    np.testing.assert_array_equal(agent.W[-1], 0)
    with pytest.raises(IndexError):
        agent(one)
    agent.train(one, one, 2)
    assert agent.t == 0
    with pytest.raises(ValueError, match="gamma"):
        Hinf(one, one, 2, gamma=1)


def test_hinf_matrix_saddle_stationarity():
    A = np.array([[0.5, 0.1], [0.0, 1.0]])
    B = np.array([[1.0], [0.5]])
    Q = np.array([[2.0, -0.1], [-0.1, 0.75]])
    R = np.array([[3.0]])
    agent = Hinf(A, B, 5, Q, R, gamma=3)
    P = np.zeros((2, 2))
    for K, W in zip(np.asarray(agent.K)[::-1], np.asarray(agent.W)[::-1]):
        F = A - B @ K + W
        assert np.linalg.eigvalsh(P).max() < 9
        np.testing.assert_allclose(R @ K, B.T @ P @ F, atol=1e-6)
        np.testing.assert_allclose(9 * W, P @ F, atol=1e-6)
        P = Q + K.T @ R @ K - 9 * W.T @ W + F.T @ P @ F


def test_hinf_search_expands_and_keeps_feasible_solution():
    one = jnp.eye(1)
    agent = Hinf(one, one, 2, Q=144 * one)
    assert agent.gamma > 12
    assert 0 < agent.K[0, 0, 0] < 1
    assert np.isfinite(agent.W).all()


@pytest.mark.parametrize("feedback", [0.0, 0.4])
def test_drc_gradient_includes_past_hypothetical_actions(feedback):
    one = jnp.eye(1)
    agent = DRC(
        0.5 * one, one, K=feedback * one, m=1, h=2, cost_fn=lambda y, u: jnp.sum(y**2)
    )
    M = jnp.array([[[0.25]]])
    y_nat = jnp.array([[[3.0]], [[2.0]], [[1.0]]])
    # Simulate two steps directly, without using Markov operators.
    def loss(weight):
        z = 0.0
        for y in (1.0, 2.0):
            u = weight * y - feedback * (y + z)
            z = 0.5 * z + u
        return (3.0 + z) ** 2

    reference = (loss(0.25001) - loss(0.24999)) / 2e-5
    gradient = agent.grad(M, agent.G, y_nat, 99 * jnp.ones_like(agent.us))
    np.testing.assert_allclose(gradient, reference, rtol=1e-6)


def test_drc_nature_observation_retains_older_inputs():
    one = jnp.eye(1)
    agent = DRC(0.5 * one, one, C=2 * one, h=1, m=1)
    agent.update(3 * one, 2 * one)
    agent.update(5 * one, -one)
    # At t=2 the +2 input still contributes 1 to z, cancelling the -1 input.
    agent.update_noise(7 * one)
    np.testing.assert_allclose(agent.y_nat[:, 0, 0], [7, 1])


def test_bpc_normalized_directions_and_delayed_gradient():
    one = jnp.eye(1)
    agent = BPC(one, one, K=0 * one, H=2, delta=0.1, lr_scale=0.001)
    for _ in range(2):
        agent.update(one, one, 0.0)
        np.testing.assert_allclose(np.linalg.norm(agent.M), 0.1, rtol=1e-6)
    directions = np.asarray(agent.eps)
    np.testing.assert_allclose(np.linalg.norm(directions.reshape(2, -1), axis=1), 1)
    agent.update(one, one, 2.0)
    np.testing.assert_allclose(agent.center, 0)
    agent.update(one, one, 0.0)
    np.testing.assert_allclose(agent.center, -0.001 * 2 / 0.1 * 2 * directions.sum(0), atol=1e-7)


def test_bpc_previous_cost_matches_explicit_update_and_projects():
    one = jnp.eye(1)
    a, b = (BPC(one, one, K=0 * one, H=1, radius=0.25, delta=0.05) for _ in range(2))
    previous_cost = 0
    for cost in (1, 100, 3, 0):
        u = a(one, previous_cost)
        np.testing.assert_allclose(u, b.get_action(one))
        assert float(jnp.linalg.norm(a.M)) <= 0.250001
        b.update(one, u, cost)
        previous_cost = cost


@pytest.mark.parametrize("cls", [BPC, GPC, DRC])
def test_jax_scan_matches_flat_state_rollout(cls):
    A, B = 0.4 * jnp.eye(2), jnp.ones((2, 1))
    kw = {"K": jnp.zeros((1, 2))}
    if cls == GPC:
        kw["radius"] = 0.1
    states = jnp.arange(10.0).reshape(-1, 2) / 8

    def advance(controller, x):
        u = controller(x, 0.1) if cls == BPC else controller(x)
        return controller, u

    agent = cls(A, B, **kw)
    actions = [advance(agent, x)[1] for x in states]
    scanned, outputs = jax.lax.scan(advance, cls(A, B, **kw), states)
    assert outputs.shape == (5, 1)
    np.testing.assert_allclose(outputs, actions, atol=1e-6)
    np.testing.assert_allclose(scanned.M, agent.M, atol=1e-6)


def test_adaptive_time_varying_disturbance_and_expert_lifetimes():
    one = jnp.eye(1)
    agent = Adaptive(15, GPC, 0.5 * one, one, life_lower_bound=1, expert_density=7)
    x = one
    for i in range(15):
        A = one * (0.5 if i % 2 else 0.75)
        u = agent(x, A, one)
        x = A @ x + u
        if i:
            np.testing.assert_allclose(agent.w[-1], 0, atol=1e-6)
            for learner in agent.learners.values():
                np.testing.assert_allclose(learner.noise_history[-1], 0, atol=1e-6)
        assert np.isfinite(agent.weights).all() and agent.weights.max() > 0


class Integrator:
    """Two-stage integrator that reports a reward and randomizes each reset."""

    H, action_dim, resets = 2, 1, 0

    def reset(self):
        self.resets += 1
        self.state = jnp.array([float(self.resets)])
        return self.state

    def step(self, action):
        self.state = self.state + action
        return self.state, -self.c(self.state, action), False, {}

    def c(self, x, u):
        return x @ x + u @ u

    def f_x(self, x, u):
        return jnp.eye(1)

    f_u = f_x

    def c_x(self, x, u):
        return 2 * x

    def c_u(self, x, u):
        return 2 * u

    def c_xx(self, x, u):
        return 2 * jnp.eye(1)

    c_uu = c_xx


def test_ilqr_uses_stage_cost_and_fixed_initial_state():
    log = []
    _, U, _, _, c = iLQR_loop(Integrator(), jnp.zeros((2, 1)), 1, log)
    np.testing.assert_allclose(U, [[-0.5], [0]])
    np.testing.assert_allclose(c, 1.5)
    assert len(log) == 1
    agent = ILQR()
    with pytest.raises(RuntimeError):
        agent(None)
    agent.train(Integrator(), 1)
    np.testing.assert_allclose(agent(None), [-0.5])
    agent.train(Integrator(), 1)
    np.testing.assert_allclose(agent(None), [-0.5])


def test_ilqr_mixed_cost_derivative_and_singular_action():
    one = jnp.eye(1)
    zero = jnp.zeros(1)
    _, K = backward_pass([(one, one)], [(zero, zero, 2 * one, 4 * one, 0.5 * one)])
    np.testing.assert_allclose(K, -0.125)
    k, K = backward_pass([(one, one)], [(zero, zero, one, 0 * one)])
    np.testing.assert_allclose(k, 0)
    np.testing.assert_allclose(K, 0)


def test_pid_discrete_integral_and_derivative():
    pid = PID([1, 2, 3], RC=0, dt=0.5)
    np.testing.assert_allclose(pid(2.0), 2 + 2 * 1 + 3 * 4)
    np.testing.assert_allclose(pid(1.0), 1 + 2 * 1.5 - 3 * 2)
    assert np.isfinite(PID()(1.0))


def test_deep_score_uses_category_indices_and_stable_logits():
    agent = Deep(1, jnp.array([7, 12]))
    agent.W = jnp.array([[1000.0, 1000.0]])
    action = agent(jnp.ones(1))
    agent.feed(1.0)
    np.testing.assert_allclose(agent.probs, [0.5, 0.5])
    expected = [[0.5, -0.5]] if action == 7 else [[-0.5, 0.5]]
    np.testing.assert_allclose(agent.episode_grads[0], expected)


def test_gpc_weights_affect_default_surrogate_even_with_fixed_gain():
    one = jnp.eye(1)
    kwargs = dict(A=one, B=one, Q=3 * one, R=5 * one, K=0 * one, H=1, HH=1)
    agent = GPC(**kwargs)
    noise = jnp.array([[[2.0]], [[1.0]]])
    M = jnp.array([[[0.5]]])
    # u_0=2M, x_1=2M+1, u_1=M. Differentiate 3(2M+1)^2 + 5M^2.
    np.testing.assert_allclose(agent.policy_loss(M, noise), 13.25)
    np.testing.assert_allclose(agent.grad(M, noise), 29.0)
    custom = GPC(**kwargs, cost_fn=lambda x, u: jnp.sum(x))
    np.testing.assert_allclose(custom.policy_loss(M, noise), 2.0)
