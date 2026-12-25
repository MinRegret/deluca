"""Independent transition, derivative and time indexing checks."""
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from deluca.agents import DRC, GPC, LQR
from deluca.envs import (
    Acrobot, CartPole, DelayLung, LDS, LearnedLung, MountainCar, Pendulum, PlanarQuadrotor,
)
from deluca.envs.lung import BreathWaveform


@pytest.mark.parametrize("cls", [DRC, LQR, GPC])
def test_noisy_scan_matches_eager_loop(cls):
    A = jnp.array([[.8, .5], [0, .8]])
    B = jnp.array([[0.], [.8]])

    def initialize():
        return LDS(2, 1, A, B), cls(A, B)

    def advance(carry, t):
        env, policy = carry
        action = policy(env.obs)
        obs = env.step(action, disturbance=.5*jnp.sin(t))
        return (env, policy), obs

    carry = initialize()
    expected = [advance(carry, t)[1] for t in range(8)]
    _, actual = jax.lax.scan(advance, initialize(), jnp.arange(8))
    np.testing.assert_allclose(actual, expected, atol=2e-6)


def test_partial_observation_uses_disturbed_state():
    env = LDS(2, 1, jnp.eye(2), jnp.ones((2, 1)), jnp.array([[2., -1.]]))
    env.state = jnp.ones((2, 1))
    obs = env.step(jnp.array([1.]), jnp.array([.1, .4]))
    np.testing.assert_allclose(obs, [[1.8]], atol=1e-6)
    assert env.t == 1
    assert env.reset().shape == (1, 1) and env.t == 0


@pytest.mark.parametrize("cls", [MountainCar, Pendulum, PlanarQuadrotor])
def test_stage_cost_and_jacobians(cls):
    env = cls()
    x, u = env.reset(), jnp.full(env.action_dim, .25)
    before = env.c(x, u)
    next_state, reported, _, _ = env.step(u)
    assert before.shape == ()
    np.testing.assert_allclose(before, reported if cls == PlanarQuadrotor else -reported)
    np.testing.assert_allclose(env.f(x, u), next_state)
    for variable, derivative, argument in [(x, env.f_x, 0), (u, env.f_u, 1)]:
        def f(v):
            return env.f(v, u) if argument == 0 else env.f(x, v)

        e = .001 * jnp.ones_like(variable)
        expected = (f(variable + e) - f(variable - e)) / .002
        np.testing.assert_allclose(derivative(x, u).sum(axis=1), expected, atol=3e-4)


def test_mountain_car_crossing_bonus_and_wall():
    env = MountainCar()
    u = jnp.zeros(1)
    assert env.c(jnp.array([-.5, 0.]), u) == 0
    env.state = jnp.array([.44, .04])
    _, reward, done, _ = env.step(u)
    assert done and reward == 100.
    np.testing.assert_allclose(env.f(jnp.array([-1.2, -.05]), u), [-1.2, 0.])


def test_quadrotor_hover_and_finite_differences():
    env = PlanarQuadrotor(autodiff=False)
    x, u = env.goal_state, env.goal_action
    np.testing.assert_allclose(env.f(x, u), x, atol=1e-6)
    np.testing.assert_allclose(env.f_u(x, u), PlanarQuadrotor().f_u(x, u), atol=1e-4)


def test_cartpole_reward_and_acrobot_observation():
    env = CartPole()
    env.state = jnp.array([2.5, 0., 0., 0.])
    _, reward, done, _ = env.step(1)
    assert done and reward == 1
    acrobot = Acrobot()
    assert acrobot.reset().shape == acrobot.step(1)[0].shape == (6,)


@pytest.mark.parametrize("delay", [0, 1, 3])
def test_delay_lung_impulse_and_clock(delay):
    env = DelayLung(delay=delay, control_gain=.02, dt=.03)
    pressures = [env.step((10. if t == 0 else 0., 0.))[0]["measured"] for t in range(delay+1)]
    np.testing.assert_allclose(pressures, [0.] * delay + [.2], atol=1e-5)
    assert env.time == pytest.approx(.03*(delay+1))


def test_waveform_period_and_model_replay():
    wave = BreathWaveform(keypoints=[.1, .5, .8, 2.])
    np.testing.assert_allclose(wave.at(.25), wave.at(2.25))
    path = Path(__file__).resolve().parents[1] / "examples/envs/lung/learned_lung_C20_R20_PEEP10.pkl"
    env = LearnedLung.from_torch(path)
    assert env.reset()["measured"] == 10.
    obs, reward, _, _ = env.step((0., 1.))
    np.testing.assert_allclose(obs["measured"], 10.919138, atol=2e-5)
    np.testing.assert_allclose(reward, -5.)
