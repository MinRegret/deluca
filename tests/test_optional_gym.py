"""Gym is needed only for the four classic environments with Gym spaces."""
from pathlib import Path
import subprocess
import sys

import pytest


def test_agents_and_simulators_without_gym():
    # Test the first import even when other tests have loaded Gym already.
    subprocess.run(
        [sys.executable, "-c", "from tests import test_optional_gym as t; t._check_without_gym()"],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def _check_without_gym():
    import deluca
    from deluca.agents import OSC, DSC
    from scripts.check_spectral import experiments

    assert callable(experiments)
    assert "gym" not in sys.modules and "deluca.envs" not in sys.modules
    sys.modules["gym"] = None
    from deluca import Env, make_env
    from deluca.envs import LDS, DelayLung, PlanarQuadrotor

    for cls in (LDS, DelayLung, PlanarQuadrotor):
        assert issubclass(cls, Env)
        assert isinstance(make_env(cls.__name__), cls)

    env = LDS()
    for controller in (OSC, DSC):
        action = controller(env.A, env.B)(env.obs)
        assert env.step(action).shape == (1, 1)

    for name in ("Acrobot", "CartPole", "MountainCar", "Pendulum"):
        with pytest.raises(ImportError, match="environments"):
            getattr(deluca.envs, name)
        with pytest.raises(ImportError, match="environments"):
            make_env(name)
    with pytest.raises(ValueError, match="not found"):
        make_env("Unknown")


def test_gym_registry_and_spaces():
    gym = pytest.importorskip("gym")
    from deluca import Env, make_env
    from deluca.envs import Acrobot, CartPole, MountainCar, Pendulum

    assert issubclass(Env, gym.Env)
    for cls in (Acrobot, CartPole, MountainCar, Pendulum):
        env = make_env(cls.__name__)
        assert isinstance(env, cls)
        assert isinstance(env.action_space, gym.spaces.Space)
        assert isinstance(env.observation_space, gym.spaces.Space)
        assert env.observation_space.contains(env.reset())
