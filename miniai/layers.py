import math
from operator import mul

from .matrix import he_init, zeros


def relu(x):
    return x if x > 0.0 else 0.0


def relu_grad(x):
    return 1.0 if x > 0.0 else 0.0


def sigmoid(x):
    if x >= 0.0:
        return 1.0 / (1.0 + math.exp(-x))
    e = math.exp(x)
    return e / (1.0 + e)


def tanh(x):
    return math.tanh(x)


def softmax(row):
    m = max(row)
    exps = [math.exp(v - m) for v in row]
    s = sum(exps)
    return [e / s for e in exps]


def identity(x):
    return x


def identity_grad(x):
    return 1.0


ACTIVATIONS = {
    "relu": (relu, relu_grad),
    "sigmoid": (sigmoid, None),
    "tanh": (tanh, None),
    "softmax": (None, None),
    "identity": (identity, identity_grad),
}


def _dot(a, b):
    return sum(map(mul, a, b))


class Dense:
    def __init__(self, n_in, n_out, activation="relu"):
        if activation not in ACTIVATIONS:
            raise ValueError(f"unbekannte Aktivierung: {activation}")
        self.n_in = n_in
        self.n_out = n_out
        self.activation = activation
        self.W = he_init(n_in, n_out)
        self.b = [0.0] * n_out
        self.dW = zeros(n_in, n_out)
        self.db = [0.0] * n_out
        self._input = None
        self._z = None
        self._a = None

    def forward(self, x_batch):
        self._input = x_batch
        w_cols = list(zip(*self.W))
        b = self.b
        z = [[bj + _dot(row, wj) for bj, wj in zip(b, w_cols)] for row in x_batch]
        self._z = z
        if self.activation == "softmax":
            self._a = [softmax(row) for row in z]
        else:
            fn, _ = ACTIVATIONS[self.activation]
            self._a = [[fn(v) for v in row] for row in z]
        return self._a

    def backward(self, grad_output):
        a = self._a
        if self.activation == "softmax":
            grad_z = grad_output
        elif self.activation == "sigmoid":
            grad_z = [[v * (1.0 - v) * g for v, g in zip(arow, grow)]
                      for arow, grow in zip(a, grad_output)]
        elif self.activation == "tanh":
            grad_z = [[(1.0 - v * v) * g for v, g in zip(arow, grow)]
                      for arow, grow in zip(a, grad_output)]
        else:
            _, gfn = ACTIVATIONS[self.activation]
            z = self._z
            grad_z = [[gfn(v) * g for v, g in zip(zrow, grow)]
                      for zrow, grow in zip(z, grad_output)]

        batch = len(grad_output)
        inv = 1.0 / batch
        input_t = list(zip(*self._input))
        gradz_t = list(zip(*grad_z))
        self.dW = [[_dot(input_t[i], gradz_t[j]) * inv for j in range(self.n_out)]
                   for i in range(self.n_in)]
        self.db = [sum(col) * inv for col in gradz_t]

        w_rows = self.W
        grad_input = [[_dot(grow, w_rows[i]) for i in range(self.n_in)]
                      for grow in grad_z]
        return grad_input

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]
