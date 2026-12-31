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
        0.5 * one, one, K=feedback * one, m=1, h=2,
        cost_fn=lambda y, u: jnp.sum(y**2 + 2 * u**2),
    )
    M = jnp.array([[[0.25]]])
    y_nat = jnp.array([[[3.0]], [[2.0]], [[1.0]]])

    # Choose disturbances giving baseline-only observations 1, 2, 3.
    # Replay the full plant directly, without using Markov operators.
    def loss(weight):
        x = 1.0
        for y in (1.0, 2.0):
            w = y + 1 - (0.5 - feedback) * y
            u = weight * y - feedback * x
            x = 0.5 * x + u + w
        return x**2 + 2 * (weight * 3 - feedback * x)**2

    reference = (loss(0.25001) - loss(0.24999)) / 2e-5
    actual = agent.policy_loss(M, agent.G, y_nat, agent.us)
    np.testing.assert_allclose(actual, loss(0.25), rtol=1e-6)
    gradient = agent.grad(M, agent.G, y_nat, 99 * jnp.ones_like(agent.us))
    np.testing.assert_allclose(gradient, reference, rtol=1e-6)


def test_drc_matches_chapter_15_grc_with_full_replay():
    # Algorithm 9 with one lag and a scalar observation of a two-state plant.
    A = np.array([[.5, .3], [0., .6]])
    b, c = np.array([.2, 1.]), np.array([1., -.5])
    noise = [[.1, .5], [-1., .2], [.3, -.2], [0., 0.]]
    agent = DRC(jnp.array(A), jnp.array(b[:, None]), C=jnp.array(c[None, :]),
                m=2, h=len(noise) - 1, decay=False, lr_scale=.05, RM=.25)
    M = np.array([.2, -.1])
    agent.M = jnp.array(M[:, None, None])
    x = natural = np.array([1., -.5])
    previous = 0.
    # For a fixed M, the counterfactual state equals natural + S @ M.
    S = np.zeros((2, 2))
    for w in noise:
        features = np.array([c @ natural, previous])
        u = features @ M
        actual = agent(jnp.array([c @ x]))
        np.testing.assert_allclose(actual, u, atol=1e-6)
        y = c @ (natural + S @ M)
        M -= .05 * 2 * (y * (c @ S) + u * features)
        M *= .25 / max(.25, np.linalg.norm(M))
        np.testing.assert_allclose(agent.M.ravel(), M, atol=1e-6)
        S = A @ S + np.outer(b, features)
        previous = features[0]
        natural = A @ natural + w
        x = A @ x + b * u + w


def test_drc_nature_observation_retains_older_inputs():
    one = jnp.eye(1)
    agent = DRC(0.5 * one, one, C=2 * one, h=1, m=1)
    agent.update(3 * one, 2 * one)
    agent.update(5 * one, -one)
    # At t=2 the +2 input still contributes 1 to z, cancelling the -1 input.
    agent.update_noise(7 * one)
    np.testing.assert_allclose(agent.y_nat[:, 0, 0], [7, 1])


def test_drc_feedback_reconstructs_baseline_with_partial_observations():
    A = jnp.array([[1.2, 0.1], [0., 0.6]])
    B = jnp.array([[1.], [0.2]])
    C = jnp.array([[1., -0.5]])
    K = jnp.array([[0.7]])
    agent = DRC(A, B, C=C, K=K, m=2, h=1)
    x = baseline = jnp.array([1., -0.2])
    # External inputs can differ from the learned action. Include measurement
    # noise in both trajectories, including the baseline feedback.
    for u, noise in [(1.5, .2), (-1., -.1), (.1, .05), (0., 0.)]:
        y = C @ x + noise
        y0 = C @ baseline + noise
        action = jnp.array([u])
        agent.update(y, action)
        np.testing.assert_allclose(agent.y_nat[0, :, 0], y0, atol=1e-6)
        x = A @ x + B @ action
        baseline = A @ baseline - B @ K @ y0


def test_drc_feedback_stabilizes_the_natural_response():
    # Without feedback in the reconstruction, y_nat grew as 1.2**t and
    # the state became nonfinite within 250 steps even with no disturbances.
    one = jnp.eye(1)
    agent = DRC(1.2 * one, one, K=0.7 * one, m=1, h=10, lr_scale=.03, RM=1)

    def step(carry, _):
        policy, x = carry
        u = policy(x)
        return (policy, 1.2 * x + u), (x[0, 0], policy.y_nat[0, 0, 0])

    _, (states, natural) = jax.lax.scan(step, (agent, one), None, length=250)
    np.testing.assert_allclose(natural[:32], 0.5 ** np.arange(32), rtol=1e-5)
    assert np.isfinite(states).all()
    assert np.max(np.abs(states[30:])) < 1e-6


def test_drc_default_settings_on_sinusoidal_example():
    # Seeds 47 and 164 expose oversized updates and a loose radius,
    # respectively, in the LDS_DRC example.
    A = jnp.array([[.8, .5], [0., .8]])
    B = jnp.array([[0.], [.8]])
    starts = jnp.array([[-.8254143, 1.8492788], [2.3667169, 1.378857]])

    def step(carry, t):
        agent, x = carry
        u = agent(x)
        x_next = A @ x + B @ u + .5 * jnp.sin(t)
        return (agent, x_next), x @ x + u @ u

    def mean_cost(x0):
        _, losses = jax.lax.scan(step, (DRC(A, B), x0), jnp.arange(100))
        return losses.mean()

    costs = jax.vmap(mean_cost)(starts)
    assert costs[0] < 1.0
    assert costs[1] < 3.0


def test_bpc_normalized_directions_and_delayed_gradient():
    one = jnp.eye(1)
    agent = BPC(one, one, K=0 * one, H=2, delta=0.1, lr_scale=0.001, decay=False)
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
