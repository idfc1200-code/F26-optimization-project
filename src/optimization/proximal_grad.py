from .lasso import LASSO


class ProximalGradient:
    def __init__(self, problem: LASSO):
        self.problem = problem
        self.num_iter = 0
        self.objective_history = []
        self.x_history = []

    def solve(self, x0, max_iter=1000, tol=1e-6):
        raise NotImplementedError("Subclasses should implement this method.")

    def _step(self, x):
        raise NotImplementedError("Subclasses should implement this method.")