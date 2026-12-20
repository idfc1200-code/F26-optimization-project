import numpy as np
from dataclasses import dataclass

@dataclass
class Result:
    x: np.ndarray
    objective: list[float]
    x_history: list[np.ndarray]
    iterations: int
    converged: bool


class LASSO:
    """
    F(x) = 1/2 * |Ax - b|_{2}^{2} + lambda|x|_{1} 
    """
    def __init__(self, A: np.ndarray, b: np.ndarray, lam: float):
        self.A = np.asarray(A, dtype=float)
        self.b = np.asarray(b, dtype=float)
        self.lam = float(lam)
        self._L = None

    def _residual(self, x):
        if np.shape(x) != (self.A.shape[1],):
            raise ValueError("x must be a vector of length A.shape[1]")
        return self.A @ x - self.b

    def __call__(self, x):
        return 0.5 * np.linalg.norm(self._residual(x)) ** 2 + self.lam * np.linalg.norm(x, 1)

    def gradient(self, x):
        return self.A.T @ self._residual(x)

    def proximal_operator(self, x, step_size):
        threshold = self.lam * step_size
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

    def duality_gap(self, x):
        """Primal-dual gap for LASSO (an upper bound on objective error)."""
        residual = self._residual(x)
        correlation = np.linalg.norm(self.A.T @ residual, ord=np.inf)
        # For lambda=0, zero is always a feasible dual point.
        if self.lam == 0:
            dual = np.zeros_like(residual)
        else:
            dual = residual / max(1.0, correlation / self.lam)
        dual_value = -0.5 * np.dot(dual, dual) - np.dot(self.b, dual)
        primal = 0.5 * np.dot(residual, residual) + self.lam * np.linalg.norm(x, 1)
        return float(primal - dual_value)

    @property
    def lipschitz_constant(self):
        if self._L is None:
            self._L = np.linalg.norm(self.A, ord=2) ** 2
        return self._L

    @property
    def step_size(self):
        L = self.lipschitz_constant
        return 1.0 / L if L > 0 else 1.0
