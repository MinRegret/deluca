"""Independent transition, derivative and time indexing checks."""
from pathlib import Path

import numpy as np
import pytest

from deluca.agents import DRC, GPC, LQR
from deluca.envs import (
    Acrobot, CartPole, DelayLung, LDS, LearnedLung, MountainCar, Pendulum, PlanarQuadrotor,
)
from deluca.envs.lung import BreathWaveform


@pytest.mark.parametrize("cls", [DRC, LQR, GPC])
def test_noisy_rollout_matches_direct_updates(cls):
    A = np.array([[.8, .5], [0, .8]])
    B = np.array([[0.], [.8]])
    env = LDS(2, 1, A, B)
    policy, reference = cls(A, B), cls(A, B)
    x = env.obs.copy()
    for t in range(8):
        w = .5 * np.sin(t)
        x = A @ x + B @ reference(x) + w
        actual = env.step(policy(env.obs), disturbance=w)
        np.testing.assert_allclose(actual, x, atol=2e-6)


def test_partial_observation_uses_disturbed_state():
    env = LDS(2, 1, np.eye(2), np.ones((2, 1)), np.array([[2., -1.]]))
    env.state = np.ones((2, 1))
    obs = env.step(np.array([1.]), np.array([.1, .4]))
    np.testing.assert_allclose(obs, [[1.8]], atol=1e-6)
    assert env.t == 1
    assert env.reset().shape == (1, 1) and env.t == 0


@pytest.mark.parametrize("cls", [MountainCar, Pendulum, PlanarQuadrotor])
def test_stage_cost_and_jacobians(cls):
    env = cls()
    x, u = env.reset(), np.full(env.action_dim, .25)
    before = env.c(x, u)
    next_state, reported, _, _ = env.step(u)
    assert before.shape == ()
    np.testing.assert_allclose(before, reported if cls == PlanarQuadrotor else -reported)
    np.testing.assert_allclose(env.f(x, u), next_state)
    for variable, derivative, argument in [(x, env.f_x, 0), (u, env.f_u, 1)]:
        def f(v):
            return env.f(v, u) if argument == 0 else env.f(x, v)

        e = .001 * np.ones_like(variable)
        expected = (f(variable + e) - f(variable - e)) / .002
        np.testing.assert_allclose(derivative(x, u).sum(axis=1), expected, atol=3e-4)


def test_mountain_car_crossing_bonus_and_wall():
    env = MountainCar()
    u = np.zeros(1)
    assert env.c(np.array([-.5, 0.]), u) == 0
    env.state = np.array([.44, .04])
    _, reward, done, _ = env.step(u)
    assert done and reward == 100.
    np.testing.assert_allclose(env.f(np.array([-1.2, -.05]), u), [-1.2, 0.])


def test_quadrotor_hover_and_finite_differences():
    env = PlanarQuadrotor(autodiff=False)
    x, u = env.goal_state, env.goal_action
    np.testing.assert_allclose(env.f(x, u), x, atol=1e-6)
    np.testing.assert_allclose(env.f_u(x, u), PlanarQuadrotor().f_u(x, u), atol=1e-4)


def test_cartpole_reward_and_acrobot_observation():
    env = CartPole()
    env.state = np.array([2.5, 0., 0., 0.])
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

def test_state_action_derivatives_and_mixed_blocks():
    env = LDS()
    x, u = np.array([1.2, -2.]), np.array([.4])

    def cost(x, u):
        return x[0]**2 + x[0]*x[1] + 3*x[1]*u[0] + 2*u[0]**2

    dx, du = env.jacobian(cost, x, u)
    np.testing.assert_allclose(dx, [.4, 2.4])
    np.testing.assert_allclose(du, [-4.4])
    (xx, xu), (ux, uu) = env.hessian(cost, x, u)
    np.testing.assert_allclose(xx, [[2., 1.], [1., 0.]], atol=1e-7)
    np.testing.assert_allclose(xu, [[0.], [3.]], atol=1e-7)
    np.testing.assert_allclose(ux, xu.T, atol=1e-7)
    np.testing.assert_allclose(uu, [[4.]], atol=1e-7)


def test_vector_derivatives_preserve_column_shapes():
    def dynamics(x, u):
        return np.array([x[0]**2, x[1]*u[0]])

    env = LDS()
    x, u = np.array([[2.], [1.]]), np.array([[.25]])
    J, B = env.jacobian(dynamics, x, u)
    assert J.shape == (2, 1, 2, 1) and B.shape == (2, 1, 1, 1)
    np.testing.assert_allclose(J[:, 0, :, 0], np.diag([4., .25]))
    np.testing.assert_allclose(B[:, 0, 0, 0], [0., 1.])
    (xx, xu), _ = env.hessian(dynamics, x, u)
    assert xx.shape == (2, 1, 2, 1, 2, 1)
    assert xu.shape == (2, 1, 2, 1, 1, 1)
    np.testing.assert_allclose(xx[0].squeeze(), np.diag([2., 0.]), atol=1e-7)
    np.testing.assert_allclose(xu[1].squeeze(), [0., 1.], atol=1e-7)


def test_quadrotor_jacobians_at_nonzero_angle():
    env, numerical = PlanarQuadrotor(placebo=2), PlanarQuadrotor(placebo=2, autodiff=False)
    x, u = np.arange(6) * .2, np.array([.1, .5, .2, .3])
    for name in ("f_x", "f_u"):
        np.testing.assert_allclose(
            getattr(env, name)(x, u), getattr(numerical, name)(x, u), atol=1e-9
        )


def test_pendulum_custom_reward_with_mixed_curvature():
    env = Pendulum(reward_fn=lambda x, u: -(x[0] + 2*u[0])**2 - x[1]**2)
    x, u = np.array([1., .5]), np.array([.25])
    np.testing.assert_allclose(env.c_x(x, u), [3., 1.])
    np.testing.assert_allclose(env.c_u(x, u), [6.])
    np.testing.assert_allclose(env.c_xx(x, u), np.diag([2., 2.]), atol=1e-7)
    np.testing.assert_allclose(env.c_uu(x, u), [[8.]], atol=1e-7)
    np.testing.assert_allclose(env.c_ux(x, u), [[4., 0.]], atol=1e-7)
