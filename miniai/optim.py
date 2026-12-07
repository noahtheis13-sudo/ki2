class SGD:
    def __init__(self, lr=0.01, momentum=0.0):
        self.lr = lr
        self.momentum = momentum
        self._velocity = {}

    def _is_matrix(self, param):
        return len(param) > 0 and isinstance(param[0], list)

    def step(self, params_and_grads):
        for param, grad in params_and_grads:
            if self._is_matrix(param):
                self._update_matrix(param, grad)
            else:
                self._update_vector(param, grad)

    def _update_matrix(self, param, grad):
        if self.momentum:
            key = id(param)
            vel = self._velocity.get(key)
            if vel is None:
                vel = [[0.0] * len(row) for row in grad]
                self._velocity[key] = vel
            for i in range(len(param)):
                prow, grow, vrow = param[i], grad[i], vel[i]
                for j in range(len(prow)):
                    vrow[j] = self.momentum * vrow[j] - self.lr * grow[j]
                    prow[j] += vrow[j]
        else:
            for i in range(len(param)):
                prow, grow = param[i], grad[i]
                for j in range(len(prow)):
                    prow[j] -= self.lr * grow[j]

    def _update_vector(self, param, grad):
        if self.momentum:
            key = id(param)
            vel = self._velocity.get(key)
            if vel is None:
                vel = [0.0] * len(grad)
                self._velocity[key] = vel
            for j in range(len(param)):
                vel[j] = self.momentum * vel[j] - self.lr * grad[j]
                param[j] += vel[j]
        else:
            for j in range(len(param)):
                param[j] -= self.lr * grad[j]
