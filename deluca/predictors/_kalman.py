"""One-step Kalman prediction with known dynamics and noise covariances."""

import numpy as np

from ._validation import _array, _vector


def _covariance(value, size, name):
    matrix = _array(value, name)
    if matrix.shape != (size, size):
        raise ValueError(f"{name} must have shape ({size}, {size})")
    tol = 10 * size * np.finfo(float).eps * np.linalg.norm(matrix, ord=np.inf)
    if np.max(np.abs(matrix - matrix.T)) > tol or np.linalg.eigvalsh(matrix)[0] < -tol:
        raise ValueError(f"{name} must be symmetric positive semidefinite")
    return (matrix + matrix.T) / 2


class KalmanFilter:
    """Predict y[t] = C s[t] + D x[t] + v[t] before observing y[t].

    The state evolves as s[t+1] = A s[t] + B x[t] + w[t]. The process
    noise w and measurement noise v are zero-mean, white and mutually
    uncorrelated, with covariances Q and R, and uncorrelated with s[0].
    The default state is known to start at zero and D defaults to zero.

    At the start of round t, mean and cov are the state estimate and
    error covariance given observations through t-1. A vector or column
    input produces a vector or column prediction, respectively.
    """

    def __init__(self, A, B, C, Q, R, *, initial_mean=None, initial_cov=None, D=None):
        self.A, self.B, self.C = (_array(a, name).copy() for a, name in zip((A, B, C), "ABC"))
        if self.A.ndim != 2 or not self.A.size or self.A.shape[0] != self.A.shape[1]:
            raise ValueError("A must be square and nonempty")
        n = self.A.shape[0]
        if self.B.ndim != 2 or self.B.shape[0] != n or not self.B.size:
            raise ValueError("B must have shape (states, inputs)")
        if self.C.ndim != 2 or self.C.shape[1] != n or not self.C.size:
            raise ValueError("C must have shape (outputs, states)")
        self.input_dim = self.B.shape[1]
        self.output_dim = self.C.shape[0]
        shape = (self.output_dim, self.input_dim)
        self.D = np.zeros(shape) if D is None else _array(D, "D").copy()
        if self.D.shape != shape:
            raise ValueError(f"D must have shape {shape}")
        self.Q = _covariance(Q, n, "Q")
        self.R = _covariance(R, self.output_dim, "R")
        self.mean = np.zeros(n)
        self.cov = np.zeros((n, n))
        if initial_mean is not None:
            self.mean = _vector(initial_mean, n, "initial_mean").ravel().copy()
        if initial_cov is not None:
            self.cov = _covariance(initial_cov, n, "initial_cov")
        self.t = 0

    def predict(self, x):
        """Return the prediction for this round without changing the state."""
        x = _vector(x, self.input_dim, "x")
        prediction = self.C @ self.mean + self.D @ x.ravel()
        return prediction if x.ndim == 1 else prediction[:, None]

    __call__ = predict

    def update(self, x, y):
        """Incorporate y, advance to the next round and return the prior prediction."""
        prediction = self.predict(x)
        residual = _vector(y, self.output_dim, "y").ravel() - prediction.ravel()
        CP = self.C @ self.cov
        innovation = CP @ self.C.T + self.R
        # Least squares also handles redundant sensors and exact observations.
        K = np.linalg.lstsq(innovation, CP, rcond=None)[0].T
        corrected = self.mean + K @ residual

        # Joseph form avoids subtracting nearly equal covariance matrices.
        F = np.eye(len(self.mean)) - K @ self.C
        posterior = F @ self.cov @ F.T + K @ self.R @ K.T
        self.mean = self.A @ corrected + self.B @ np.asarray(x, dtype=float).ravel()
        prior = self.A @ posterior @ self.A.T + self.Q
        self.cov = (prior + prior.T) / 2
        self.t += 1
        return prediction
