import numpy as np
from proximal_grad import ProximalGradient
from lasso import Result


class ISTA(ProximalGradient):
    def __init__(self, problem):
        super().__init__(problem)

    def solve(self, x0, max_iter=1000, tol=1e-6):
        self._reset()
        x = np.array(x0, dtype=float, copy=True)

        self.num_iter = 0
        self.x_history = [x.copy()]
        self.objective_history = [self.problem(x)]

        error = None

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

        assert error is not None, "Error should be computed in the loop"

        return Result(
            x=x,
            objective=self.objective_history,
            x_history=self.x_history,
            iterations=self.num_iter,
            converged=error < tol 
        )
    
    def _reset(self):
        self.objective_history.clear()
        self.num_iter = 0
        self.x_history.clear()

    def _step(self, x):
        step = self.problem.step_size

        return self.problem.proximal_operator(
            x - step * self.problem.gradient(x),
            step
        )