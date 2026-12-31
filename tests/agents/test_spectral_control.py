"""Independent convolution and rollout checks for the spectral controllers."""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import DSC, OSC


def test_control_filters_are_scaled_leading_eigenvectors():
    one = jnp.eye(1)
    osc = OSC(one / 2, one, m=5, h=3, gamma=.2)
    dsc = DSC(one / 2, one, m=5, h=3, learning_m=3, learning_h=2, gamma=.2)
    for bank, m, h in [(osc.filters, 5, 3), (dsc.filters, 6, 3), (dsc.learning_filters, 3, 2)]:
        powers = 1 + np.add.outer(np.arange(m), np.arange(m))
        hankel = .8 ** powers / powers
        top = np.linalg.eigvalsh(hankel)[-h:][::-1]
        bank = np.asarray(bank)
        np.testing.assert_allclose(bank @ hankel, top[:, None] * bank, atol=1e-7)
        np.testing.assert_allclose(bank @ bank.T, np.diag(np.sqrt(top)), atol=1e-7)


def _convolve(bank, signals):
    return np.column_stack([
        np.convolve(signal, kernel)[:len(signals)]
        for kernel in np.asarray(bank) for signal in signals.T
    ])


def _gradient(loss, weights, t):
    gradient = np.empty_like(weights)
    for index in np.ndindex(weights.shape):
        delta = np.zeros_like(weights)
        delta[index] = 1e-5
        gradient[index] = (loss(weights + delta, t) - loss(weights - delta, t)) / 2e-5
    return gradient


@pytest.mark.parametrize("cls", [OSC, DSC])
@pytest.mark.parametrize("replay", [None, 2])
def test_update_matches_direct_counterfactual_rollout(cls, replay):
    A = np.array([[.6, .2], [0, .7]])
    B = np.array([[.4, -.2], [.1, .3]])
    C = np.eye(2) if cls is OSC else np.array([[1., -.5]])
    K = np.array([[.3, -.2], [.1, .2]])[:, :len(C)]
    rng = np.random.default_rng(12)
    w = rng.normal(size=(8, 2))  # w[0] is the initial state
    v = np.zeros_like(w) if cls is OSC else rng.normal(size=(len(w), 1)) / 5
    options = {} if cls is OSC else dict(C=C, learning_m=2, learning_h=1)
    agent = cls(A, B, K=K, m=3, h=2, replay=replay, decay=False, lr_scale=.01,
                radius=None, cost_fn=lambda y, u: (y**2).sum() + 2 * (u**2).sum(), **options)

    if cls is OSC:
        features = _convolve(agent.filters, w)
    else:
        # Compute the baseline observations by running a separate plant.
        natural = np.empty_like(v)
        x = w[0]
        for i in range(len(w)):
            if i:
                x = A @ x - B @ K @ natural[i - 1] + w[i]
            natural[i] = C @ x + v[i]
        # Equation (21) includes the current observation in the first
        # convolution. The second convolution starts one round back.
        lift = np.column_stack((natural, _convolve(agent.filters, natural)))
        past = np.vstack((np.zeros_like(lift[:1]), lift[:-1]))
        features = np.column_stack((lift, _convolve(agent.learning_filters, past)))

    # Replay the plant with one fixed policy. Before the replay window,
    # only baseline feedback acts. All disturbances and features are fixed.
    def cost(M, t):
        x = w[0]
        for i in range(t + 1):
            y = C @ x + v[i]
            u = -K @ y
            if replay is None or t - i <= replay:
                u += M @ features[i]
            if i < t:
                x = A @ x + B @ u + w[i + 1]
        return y @ y + 2 * (u @ u)

    weights = np.zeros((2, features.shape[1]))
    x = w[0]
    for t, feature in enumerate(features):
        y = C @ x + v[t]
        u = weights @ feature - K @ y
        np.testing.assert_allclose(agent.get_action(y), u, atol=1e-6)
        assert agent.t == t
        if t == 1:
            u = np.array([1., -2.])  # apply a different input on purpose
            agent.update(y, u)
        else:
            np.testing.assert_allclose(agent(y), u, atol=1e-6)
        weights -= .01 * _gradient(cost, weights, t)
        np.testing.assert_allclose(agent.M, weights, atol=1e-6)
        if t + 1 < len(w):
            x = A @ x + B @ u + w[t + 1]


@pytest.mark.parametrize("cls, scale", [(OSC, .03), (DSC, .01)])
def test_default_adagrad_norm_on_isolated_impulses(cls, scale):
    # With A=B=0 and c(y,u)=yu, the gradient is y times the feature
    # vector. Two isolated impulses of amplitude 1 and 2 give g and 4g.
    zero = jnp.zeros((1, 1))
    agent = cls(zero, zero, m=1, h=1, cost_fn=lambda y, u: (y * u).sum())
    for y in [0., 1., 0., 0.]:
        agent(jnp.array([y]))
    first = agent.M
    np.testing.assert_allclose(np.linalg.norm(first), scale, atol=1e-8)
    agent(jnp.array([2.]))
    np.testing.assert_allclose(agent.M, first * (1 + 4 / np.sqrt(17)), atol=1e-8)


@pytest.mark.parametrize("cls", [OSC, DSC])
def test_jitted_scan_matches_eager_updates_and_projects(cls):
    def controller():
        return cls(.5 * jnp.eye(2), jnp.ones((2, 1)), m=3, h=2, radius=.005)

    def step(agent, y):
        u = agent(y)
        return agent, (u, jnp.linalg.norm(agent.M))

    observations = jnp.arange(16.).reshape(8, 2, 1) / 8
    agent = controller()
    expected = [agent(y) for y in observations]
    scan = jax.jit(lambda policy, ys: jax.lax.scan(step, policy, ys))
    final, (actions, norms) = scan(controller(), observations)
    assert actions.shape == (8, 1, 1)
    np.testing.assert_allclose(norms.max(), .005, atol=1e-8)
    np.testing.assert_allclose(actions, expected, atol=1e-6)
    np.testing.assert_allclose(final.M, agent.M, atol=1e-6)


@pytest.mark.parametrize("cls", [OSC, DSC])
def test_cost_revealed_after_action_and_shape_checks(cls):
    eye = jnp.eye(2)
    policy = cls(eye / 2, eye, m=2, h=1, decay=False)
    y = jnp.array([1., 2.])
    u = policy.get_action(y)
    with pytest.raises(ValueError, match="obs must have shape"):
        policy(y[None, :])
    with pytest.raises(ValueError, match="u must have shape"):
        policy.update(y, u[:1])
    assert policy.t == 0
    policy.update(y, u, cost_fn=lambda y, u: u[0, 0])
    assert jnp.linalg.norm(policy.M[0]) > 0
    np.testing.assert_array_equal(policy.M[1], 0)
    previous = policy.M
    policy(y, cost_fn=lambda y, u: jnp.sum(0 * u))
    np.testing.assert_array_equal(policy.M, previous)


@pytest.mark.parametrize("options", [
    dict(h=0), dict(m=0), dict(h=2.5), dict(m=4, h=6), dict(gamma=None),
    dict(gamma=1), dict(gamma=-.1), dict(replay=0), dict(replay=1.5),
    dict(radius=-1), dict(lr_scale=float("nan")), dict(K=jnp.ones((2, 1))),
])
def test_invalid_control_parameters(options):
    with pytest.raises(ValueError):
        OSC(jnp.eye(2), jnp.eye(2), **options)


def test_invalid_dsc_dimensions():
    A, B = jnp.eye(2), jnp.ones((2, 1))
    with pytest.raises(ValueError, match="A must"):
        DSC(B, B)
    with pytest.raises(ValueError, match="B must"):
        DSC(A, B.T)
    with pytest.raises(ValueError, match="C must"):
        DSC(A, B, C=B)
    with pytest.raises(ValueError, match="m must"):
        DSC(A, B, m=0)
    with pytest.raises(ValueError, match="1 <= h <= m"):
        DSC(A, B, learning_h=3, learning_m=2)


@pytest.mark.parametrize("cls", [OSC, DSC])
def test_default_update_is_invariant_to_disturbance_scale(cls):
    A = jnp.array([[.9, .1], [0., .7]])
    B = jnp.array([[.3], [.5]])
    noise = jnp.asarray(np.random.default_rng(13).normal(size=(200, 2)))

    def step(carry, w):
        agent, x = carry
        u = agent(x)
        return (agent, A @ x + B @ u + w), u

    def run(scale):
        initial = cls(A, B), jnp.zeros(2)
        (agent, _), actions = jax.lax.scan(step, initial, scale * noise)
        return agent.M, actions

    M, u = run(1.)
    scaled_M, scaled_u = run(10.)
    assert jnp.isfinite(scaled_u).all() and jnp.linalg.norm(u) > 0
    np.testing.assert_allclose(scaled_u / 10, u, atol=1e-5)
    np.testing.assert_allclose(scaled_M, M, atol=1e-5)
