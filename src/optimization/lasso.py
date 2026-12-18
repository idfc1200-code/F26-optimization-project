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
        self.A = A
        self.b = b
        self.lam = lam
        self._L = None

    def __call__(self, x):
        return 0.5 * np.linalg.norm(self.A @ x - self.b) ** 2 + self.lam * np.linalg.norm(x, 1)

    def gradient(self, x):
        return self.A.T @ (self.A @ x - self.b)

    def proximal_operator(self, x, step_size):
        threshold = self.lam * step_size
        return np.sign(x) * np.maximum(np.abs(x) - threshold, 0)

    @property
    def lipschitz_constant(self):
        if self._L is None:
            self._L = np.linalg.norm(self.A, ord=2) ** 2
        return self._L

    @property
    def step_size(self):
        return 1 / self.lipschitz_constant
