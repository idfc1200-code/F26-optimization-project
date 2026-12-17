from proximal_grad import ProximalGradient

class FISTA(ProximalGradient):
    def __init__(self, problem):
        super().__init__(problem)
        self.t = 1
        self.y = None

    def solve(self, x0, max_iter=1000, tol=1e-6):
        pass

    def _step(self, x):
        pass