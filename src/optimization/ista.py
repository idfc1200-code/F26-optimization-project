import numpy as np
from proximal_grad import ProximalGradient


class ISTA(ProximalGradient):
    def __init__(self, problem):
        super().__init__(problem)

    def solve(self, x0, max_iter=1000, tol=1e-6):
        x = np.array(x0, dtype=float, copy=True)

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

        return self.problem.proximal_operator(
            x - step * self.problem.gradient(x),
            step
        )