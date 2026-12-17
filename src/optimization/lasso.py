import numpy as np

class LASSO:
    """
    F(x) = 1/2 * |Ax - b|_{2}^{2} + lambda|x|_{1} 
    """
    def __init__(self, A: np.matrix, b: np.ndarray, lam: float):
        self.A = A
        self.b = b
        self.lam = lam

    def __call__(self, x):
        return 0.5 * np.linalg.norm(self.A @ x - self.b) ** 2 + self.lam * np.linalg.norm(x, 1)

    def gradient(self, x):
        return self.A.T @ (self.A @ x - self.b)

    def proximal_operator(self, x, step_size):
        return np.sign(x) * np.maximum(np.abs(x) - self.lam * step_size, 0)

    @property
    def lipschitz_constant(self):
        return np.linalg.norm(self.A, ord=2) ** 2
