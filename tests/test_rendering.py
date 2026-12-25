"""Classic simulations render without OpenGL or a display."""

import jax.numpy as jnp
import numpy as np
import pytest

from deluca.envs import Acrobot, CartPole, MountainCar, Pendulum, PlanarQuadrotor


@pytest.mark.parametrize("model, size, action", [
    (Acrobot, (500, 500), 1),
    (CartPole, (400, 600), 1),
    (MountainCar, (400, 600), jnp.array([0.1])),
    (Pendulum, (500, 500), jnp.array([0.1])),
    (PlanarQuadrotor, (1000, 1000), jnp.array([0.5, 0.5])),
])
def test_classic_rendering(model, size, action):
    env = model()
    env.reset()
    start = env.state
    frame = env.render(mode="rgb_array")
    assert frame.shape == (*size, 3)
    assert frame.dtype == np.uint8
    assert frame.min() < frame.max()
    np.testing.assert_array_equal(env.state, start)

    # Drawing must not interfere with later JAX-compiled transitions.
    assert "viewer" not in env.attrs
    env.step(action)
    env.state = start.at[0].add(-0.25)
    second = env.render(mode="rgb_array")
    assert not np.array_equal(frame, second)
    assert not np.shares_memory(frame, second)
    env.close()
    env.close()
    assert env.viewer is None


def test_render_mode_switching(monkeypatch):
    import matplotlib.pyplot as plt

    monkeypatch.setattr(plt, "show", lambda **kwargs: None)
    env = Acrobot()
    env.reset()
    assert env.render() is None
    window = env.viewer.fig.number
    assert env.render("rgb_array").ndim == 3
    assert not plt.fignum_exists(window)
    with pytest.raises(ValueError):
        env.render("unsupported")
    env.close()
