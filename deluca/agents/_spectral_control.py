"""Online Spectral Control (arXiv:2504.03952) and Double Spectral Control (2505.20943)."""
from abc import ABC, abstractmethod
from numbers import Integral

import jax
import jax.numpy as jnp

from deluca.agents._gpc import quad_loss
from deluca.agents._spectral import _vector, check_step, projected_step, spectral_filters
from deluca.agents.core import Agent


def _prepend(value, history):
    return jnp.concatenate((value[None, :], history[:-1]))


class _SpectralController(Agent, ABC):
    """Projected gradient on the cost of using one fixed policy up through today."""

    def _setup(self, A, B, C, K, blocks):
        check_step(self.lr_scale, self.radius)
        if self.gamma is None:
            raise ValueError("Specify a control filter margin gamma in [0, 1)")
        r = self.replay
        if r is not None and (not isinstance(r, Integral) or isinstance(r, bool) or r < 1):
            raise ValueError("replay must be a positive integer or None")
        self.cost_fn = self.cost_fn or quad_loss
        self.A, self.B = jnp.asarray(A, dtype=float), jnp.asarray(B, dtype=float)
        if self.A.ndim != 2 or self.A.shape[0] != self.A.shape[1] or not self.A.size:
            raise ValueError("A must be square and nonempty")
        n = self.A.shape[0]
        if self.B.ndim != 2 or self.B.shape[0] != n or not self.B.size:
            raise ValueError("B must have shape (states, actions)")
        d = self.B.shape[1]
        self.C = jnp.eye(n) if C is None else jnp.asarray(C, dtype=float)
        if self.C.ndim != 2 or self.C.shape[1] != n or not self.C.size:
            raise ValueError("C must have shape (outputs, states)")
        p = self.C.shape[0]
        self.K = jnp.zeros((d, p)) if K is None else jnp.asarray(K, dtype=float)
        if self.K.shape != (d, p):
            raise ValueError("K must have shape (actions, outputs)")
        self.F = self.A - self.B @ self.K @ self.C
        self.z = jnp.zeros(n)
        self.M = jnp.zeros((d, blocks * p))
        self.grad_sq = jnp.zeros(())
        self.t = 0

        if r is None:
            # S[i,a,k] maps M[a,k] to its contribution to state i. The
            # recurrence stores the entire past's effect in constant space.
            self.S = jnp.zeros((n, d, blocks * p))
        else:
            # Finite replay uses C F^i B on the most recent corrections.
            def markov(power, _):
                return self.F @ power, self.C @ power

            _, self.G = jax.lax.scan(markov, self.B, None, r)
            self.past = jnp.zeros((r, blocks * p))

    @abstractmethod
    def _features(self, natural):
        """Return this round's features and the history for the next round."""

    def _observe(self, obs):
        y = _vector(obs, self.C.shape[0], "obs", self.M.dtype)
        natural = y.ravel() - self.C @ self.z
        features, history = self._features(natural)
        return y, natural, features, history

    def _action(self, y, features):
        u = self.M @ features - self.K @ y.ravel()
        return u if y.ndim == 1 else u[:, None]

    def get_action(self, obs):
        """Choose an action without advancing the controller."""
        y, _, features, _ = self._observe(obs)
        return self._action(y, features)

    def __call__(self, obs, cost_fn=None):
        """Act, then learn using the supplied stage cost or the constructor default."""
        y, natural, features, history = self._observe(obs)
        u = self._action(y, features)
        self._learn(y.ravel(), u.ravel(), natural, features, history, cost_fn)
        return u

    def update(self, obs, u, cost_fn=None):
        """Record an externally applied action and take one gradient step."""
        u = _vector(u, self.B.shape[1], "u", self.M.dtype)
        y, natural, features, history = self._observe(obs)
        self._learn(y.ravel(), u.ravel(), natural, features, history, cost_fn)

    def _learn(self, y, u, natural, features, history, cost_fn):
        cost = cost_fn or self.cost_fn

        def loss(M):
            # Hold disturbances fixed, replacing every replayed correction
            # by M times its original policy-independent features.
            if self.replay is None:
                out = natural + self.C @ jnp.einsum("iak,ak->i", self.S, M)
            else:
                out = natural + jnp.einsum("ipa,ia->p", self.G, self.past @ M.T)
            action = M @ features - self.K @ out
            return cost(out[:, None], action[:, None])

        gradient = jax.grad(loss)(self.M)
        self.M, self.grad_sq = projected_step(
            self.M, gradient, self.grad_sq, self.lr_scale, self.decay, self.t, self.radius
        )
        if self.replay is None:
            self.S = jnp.einsum("ij,jak->iak", self.F, self.S) + self.B[:, :, None] * features
        else:
            self.past = _prepend(features, self.past)
        # z is the state difference from baseline-only feedback. Advance
        # with the correction actually applied, after using z[t] above.
        self.z = self.F @ self.z + self.B @ (u + self.K @ y)
        self.history = history
        self.t += 1


class OSC(_SpectralController):
    """Full-state Online Spectral Control, Algorithm 1 of arXiv:2504.03952.

    Use h filters over m recovered disturbances, treating x[0] as w[-1].
    The baseline is zero. Supply K for a stabilizing baseline -K x. The
    filter margin gamma should reflect closed-loop stability.

    replay=None differentiates the full counterfactual cost at time t. An
    integer limits past corrections to that many steps. The default cost
    is ||x||² + ||u||². A custom cost_fn(x, u) receives column vectors.
    lr_scale multiplies AdaGrad-Norm by default. Set decay=False for the
    paper's constant step or True for inverse time. radius bounds the
    Frobenius norm of M, with None disabling projection.
    """

    def __init__(self, A, B, *, m=32, h=4, gamma=0.1, replay=None, K=None,
                 lr_scale=0.03, decay=None, radius=1.0, cost_fn=None):
        self.filters = spectral_filters(m, h, gamma)
        self._setup(A, B, None, K, h)
        n = self.A.shape[0]
        self.history = (jnp.zeros(n), jnp.zeros((m, n)))

    def _features(self, natural):
        previous, disturbances = self.history
        # x_nat[t] - F x_nat[t-1] = x[t] - A x[t-1] - B u[t-1].
        disturbances = _prepend(natural - self.F @ previous, disturbances)
        return (self.filters @ disturbances).ravel(), (natural, disturbances)


class DSC(_SpectralController):
    """Double Spectral Control for partial observations (arXiv:2505.20943).

    Supply observations y = C x + noise. C defaults to identity. The first
    stage lifts the baseline-only observations at lags 0..m using h filters.
    The second stage filters lifted signals at lags 1..learning_m. Both
    retain a direct term. As in Appendix A and Eq. (21), the first bank
    includes the current observation. h counts actual filters at this level.
    learning_m and learning_h default to m and h.

    K, gamma, replay, step sizes and projection work as in OSC, with y
    replacing x in both baseline feedback and cost_fn(y, u).
    """

    def __init__(self, A, B, C=None, *, m=32, h=4, learning_m=None, learning_h=None,
                 gamma=0.1, replay=None, K=None, lr_scale=0.01, decay=None,
                 radius=1.0, cost_fn=None):
        if not isinstance(m, Integral) or isinstance(m, bool) or m < 1:
            raise ValueError("m must be a positive integer")
        self.learning_m = m if learning_m is None else learning_m
        self.learning_h = h if learning_h is None else learning_h
        self.filters = spectral_filters(m + 1, h, gamma)
        self.learning_filters = spectral_filters(self.learning_m, self.learning_h, gamma)
        self._setup(A, B, C, K, (h + 1) * (self.learning_h + 1))
        p = self.C.shape[0]
        self.history = (jnp.zeros((m + 1, p)), jnp.zeros((self.learning_m, (h + 1) * p)))

    def _features(self, natural):
        observations, lifts = self.history
        observations = _prepend(natural, observations)
        lift = jnp.concatenate((natural, (self.filters @ observations).ravel()))
        features = jnp.concatenate((lift, (self.learning_filters @ lifts).ravel()))
        return features, (observations, _prepend(lift, lifts))
