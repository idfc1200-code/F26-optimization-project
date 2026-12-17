import numpy as np
from proximal_grad import ProximalGradient

class FISTA(ProximalGradient):
    def __init__(self, problem):
        super().__init__(problem)
        self.t = 1
        self.y = None

    def solve(self, x0, max_iter=1000, tol=1e-6):
        x = np.array(x0, dtype=float, copy=True)
        
        self.y = x.copy()
        self.t = 1

        self.num_iter = 0
        self.x_history = [x.copy()]
        self.objective_history = [self.problem(x)]

        for _ in range(max_iter):
            x_new = self._step(x)

            self.num_iter += 1
            self.x_history.append(x_new.copy())
            self.objective_history.append(self.problem(x_new))

            error = np.linalg.norm(x_new - x) / max(
                1.0, np.linalg.norm(x)
            )

            x = x_new

            if error < tol:
                break

        return x

    def _step(self, x):
        step = self.problem.step_size

        assert self.y is not None, "self.y should be initialized before calling _step"

        x_new = self.problem.proximal_operator(
            self.y - step * self.problem.gradient(self.y),
            step
        )
        t_new = (1 + np.sqrt(1 + 4 * self.t ** 2)) / 2
        self.y = x_new + ((self.t - 1) / t_new) * (x_new - x)
        self.t = t_new
        return x_new