import json

from .layers import Dense
from .losses import LOSSES
from .optim import SGD


class Sequential:
    def __init__(self, layers):
        self.layers = layers

    @classmethod
    def build(cls, layer_sizes, activations, loss):
        if len(activations) != len(layer_sizes) - 1:
            raise ValueError("eine Aktivierung pro Schicht außer der Eingabe nötig")
        if loss not in LOSSES:
            raise ValueError(f"unbekannter Loss: {loss}")
        layers = [Dense(layer_sizes[i], layer_sizes[i + 1], activations[i])
                  for i in range(len(layer_sizes) - 1)]
        model = cls(layers)
        model.loss_name = loss
        return model

    def forward(self, x_batch):
        out = x_batch
        for layer in self.layers:
            out = layer.forward(out)
        return out

    def predict(self, x_batch):
        return self.forward(x_batch)

    def predict_one(self, x):
        return self.forward([x])[0]

    def fit(self, X, Y, epochs=100, lr=0.01, momentum=0.9, batch_size=32, verbose=True):
        loss_fn, loss_grad = LOSSES[self.loss_name]
        opt = SGD(lr=lr, momentum=momentum)
        n = len(X)
        history = []
        for epoch in range(epochs):
            order = list(range(n))
            import random
            random.shuffle(order)
            epoch_loss = 0.0
            batches = 0
            for start in range(0, n, batch_size):
                idx = order[start:start + batch_size]
                xb = [X[i] for i in idx]
                yb = [Y[i] for i in idx]
                pred = self.forward(xb)
                epoch_loss += loss_fn(pred, yb)
                batches += 1
                grad = loss_grad(pred, yb)
                for layer in reversed(self.layers):
                    grad = layer.backward(grad)
                params = []
                for layer in self.layers:
                    params.extend(layer.params_and_grads())
                opt.step(params)
            avg = epoch_loss / max(batches, 1)
            history.append(avg)
            if verbose and (epoch % max(1, epochs // 10) == 0 or epoch == epochs - 1):
                print(f"Epoche {epoch + 1:>4}/{epochs}  Loss: {avg:.6f}")
        return history

    def accuracy(self, X, Y):
        correct = 0
        for x, y in zip(X, Y):
            pred = self.predict_one(x)
            if pred.index(max(pred)) == y.index(max(y)):
                correct += 1
        return correct / max(len(X), 1)

    def save(self, path):
        data = {
            "loss": self.loss_name,
            "layers": [
                {
                    "n_in": l.n_in,
                    "n_out": l.n_out,
                    "activation": l.activation,
                    "W": l.W,
                    "b": l.b,
                }
                for l in self.layers
            ],
        }
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        layers = []
        for spec in data["layers"]:
            layer = Dense(spec["n_in"], spec["n_out"], spec["activation"])
            layer.W = spec["W"]
            layer.b = spec["b"]
            layers.append(layer)
        model = cls(layers)
        model.loss_name = data["loss"]
        return model
