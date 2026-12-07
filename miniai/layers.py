import math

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


def sigmoid_grad_from_output(y):
    return y * (1.0 - y)


def tanh(x):
    return math.tanh(x)


def tanh_grad_from_output(y):
    return 1.0 - y * y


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
        z = []
        for row in x_batch:
            zrow = []
            for j in range(self.n_out):
                s = self.b[j]
                for i, xi in enumerate(row):
                    s += xi * self.W[i][j]
                zrow.append(s)
            z.append(zrow)
        self._z = z
        if self.activation == "softmax":
            self._a = [softmax(row) for row in z]
        else:
            fn, _ = ACTIVATIONS[self.activation]
            self._a = [[fn(v) for v in row] for row in z]
        return self._a

    def backward(self, grad_output):
        if self.activation == "softmax":
            grad_z = grad_output
        elif self.activation == "sigmoid":
            grad_z = [[v * (1.0 - v) * g for v, g in zip(arow, grow)]
                      for arow, grow in zip(self._a, grad_output)]
        elif self.activation == "tanh":
            grad_z = [[(1.0 - v * v) * g for v, g in zip(arow, grow)]
                      for arow, grow in zip(self._a, grad_output)]
        else:
            _, gfn = ACTIVATIONS[self.activation]
            grad_z = [[gfn(z) * g for z, g in zip(zrow, grow)]
                      for zrow, grow in zip(self._z, grad_output)]

        batch = len(grad_output)
        for i in range(self.n_in):
            for j in range(self.n_out):
                s = 0.0
                for n in range(batch):
                    s += self._input[n][i] * grad_z[n][j]
                self.dW[i][j] = s / batch
        for j in range(self.n_out):
            s = 0.0
            for n in range(batch):
                s += grad_z[n][j]
            self.db[j] = s / batch

        grad_input = []
        for n in range(batch):
            row = []
            for i in range(self.n_in):
                s = 0.0
                for j in range(self.n_out):
                    s += grad_z[n][j] * self.W[i][j]
                row.append(s)
            grad_input.append(row)
        return grad_input

    def params_and_grads(self):
        return [(self.W, self.dW), (self.b, self.db)]
