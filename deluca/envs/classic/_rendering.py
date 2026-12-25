"""Matplotlib viewer for the classic environments, loaded only on render."""

import numpy as np


class _Viewer:
    def __init__(self, mode, width, height):
        self.mode = mode
        size = (width / 100, height / 100)
        if mode == "rgb_array":
            from matplotlib.backends.backend_agg import FigureCanvasAgg
            from matplotlib.figure import Figure

            self.fig = Figure(figsize=size, dpi=100)
            FigureCanvasAgg(self.fig)
        else:
            import matplotlib.pyplot as plt

            self.fig = plt.figure(figsize=size, dpi=100)
        self.axes = self.fig.add_axes([0, 0, 1, 1])

    def close(self):
        if self.mode == "human":
            import matplotlib.pyplot as plt

            plt.close(self.fig)
        self.fig.clear()


def render_frame(env, mode, size, draw):
    """Draw one state with an offscreen RGB canvas or an interactive window."""
    if mode not in ("human", "rgb_array"):
        raise ValueError("mode must be 'human' or 'rgb_array'")
    if getattr(env, "state", None) is None:
        return None
    viewer = getattr(env, "viewer", None)
    if viewer is None or viewer.mode != mode:
        if viewer is not None:
            viewer.close()
        viewer = _Viewer(mode, *size)
        # Figures must never become leaves in the environment's JAX pytree.
        object.__setattr__(env, "viewer", viewer)

    ax = viewer.axes
    ax.clear()
    ax.set_aspect("equal")
    ax.set_axis_off()
    draw(ax, np.asarray(env.state))
    canvas = viewer.fig.canvas
    canvas.draw()
    if mode == "rgb_array":
        return np.asarray(canvas.buffer_rgba())[:, :, :3].copy()

    import matplotlib.pyplot as plt

    plt.show(block=False)
    canvas.flush_events()
