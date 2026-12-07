import json
import math
import random
from operator import mul

from miniai.losses import cross_entropy, cross_entropy_grad
from miniai.optim import SGD

CORPUS = '''def add(a, b):
    return a + b

def sub(a, b):
    return a - b

def mul(a, b):
    return a * b

def div(a, b):
    if b == 0:
        return None
    return a / b

def square(x):
    return x * x

def cube(x):
    return x * x * x

def is_even(n):
    return n % 2 == 0

def is_odd(n):
    return n % 2 == 1

def maximum(a, b):
    if a > b:
        return a
    return b

def minimum(a, b):
    if a < b:
        return a
    return b

def clamp(x, lo, hi):
    if x < lo:
        return lo
    if x > hi:
        return hi
    return x

def factorial(n):
    result = 1
    for i in range(1, n + 1):
        result = result * i
    return result

def fibonacci(n):
    a, b = 0, 1
    for _ in range(n):
        a, b = b, a + b
    return a

def sum_list(xs):
    total = 0
    for x in xs:
        total = total + x
    return total

def mean(xs):
    if len(xs) == 0:
        return 0
    return sum_list(xs) / len(xs)

def reverse_list(xs):
    out = []
    for i in range(len(xs) - 1, -1, -1):
        out.append(xs[i])
    return out

def contains(xs, v):
    for x in xs:
        if x == v:
            return True
    return False

def count_vowels(s):
    count = 0
    for ch in s:
        if ch in "aeiou":
            count = count + 1
    return count

def relu(x):
    if x > 0:
        return x
    return 0

def sigmoid(x):
    return 1 / (1 + math.exp(-x))

def dot(a, b):
    total = 0
    for i in range(len(a)):
        total = total + a[i] * b[i]
    return total

def matmul(A, B):
    out = []
    for row in A:
        out.append([dot(row, col) for col in zip(*B)])
    return out

def train_test_split(X, Y, ratio=0.8, seed=7):
    idx = list(range(len(X)))
    random.Random(seed).shuffle(idx)
    cut = int(ratio * len(X))
    tr, te = idx[:cut], idx[cut:]
    return ([X[i] for i in tr], [Y[i] for i in tr],
            [X[i] for i in te], [Y[i] for i in te])
'''


def _dot(a, b):
    return sum(map(mul, a, b))


class CharLM:
    def __init__(self, vocab, ctx=8, emb=16, hidden=96, seed=1):
        rng = random.Random(seed)
        self.vocab = vocab
        self.ctx = ctx
        self.emb = emb
        self.hidden = hidden
        self.stoi = {c: i for i, c in enumerate(vocab)}
        self.itos = {i: c for i, c in enumerate(vocab)}
        n_v = len(vocab)
        self.E = [[rng.gauss(0.0, 0.1) for _ in range(emb)] for _ in range(n_v)]
        s1 = (2.0 / (ctx * emb)) ** 0.5
        self.W1 = [[rng.gauss(0.0, s1) for _ in range(hidden)] for _ in range(ctx * emb)]
        self.b1 = [0.0] * hidden
        s2 = (2.0 / hidden) ** 0.5
        self.W2 = [[rng.gauss(0.0, s2) for _ in range(n_v)] for _ in range(hidden)]
        self.b2 = [0.0] * n_v
        self.dE = [[0.0] * emb for _ in range(n_v)]
        self.dW1 = [[0.0] * hidden for _ in range(ctx * emb)]
        self.db1 = [0.0] * hidden
        self.dW2 = [[0.0] * n_v for _ in range(hidden)]
        self.db2 = [0.0] * n_v
        self._cache = None

    def n_params(self):
        return (len(self.vocab) * self.emb + self.ctx * self.emb * self.hidden
                + self.hidden + self.hidden * len(self.vocab) + len(self.vocab))

    def _forward(self, window):
        x = []
        for idx in window:
            x.extend(self.E[idx])
        w1_cols = list(zip(*self.W1))
        h_pre = [bj + _dot(x, wj) for bj, wj in zip(self.b1, w1_cols)]
        h = [v if v > 0.0 else 0.0 for v in h_pre]
        w2_cols = list(zip(*self.W2))
        logits = [bj + _dot(h, wj) for bj, wj in zip(self.b2, w2_cols)]
        m = max(logits)
        exps = [math.exp(v - m) for v in logits]
        s = sum(exps)
        probs = [e / s for e in exps]
        self._cache = (window, x, h, probs)
        return probs

    def _backward(self, window, target_idx):
        _, x, h, probs = self._cache
        grad_logits = list(probs)
        grad_logits[target_idx] -= 1.0
        w2_rows = self.W2
        grad_h = [_dot(grad_logits, w2_rows[i]) for i in range(self.hidden)]
        h_pre_grad = [g if h[i] > 0.0 else 0.0 for i, g in enumerate(grad_h)]
        for j in range(len(self.vocab)):
            self.db2[j] += grad_logits[j]
        for i in range(self.hidden):
            row = self.dW2[i]
            hi = h[i]
            for j in range(len(self.vocab)):
                row[j] += hi * grad_logits[j]
        for i in range(self.ctx * self.emb):
            row = self.dW1[i]
            xi = x[i]
            for j in range(self.hidden):
                row[j] += xi * h_pre_grad[j]
        for j in range(self.hidden):
            self.db1[j] += h_pre_grad[j]
        grad_x = [_dot(h_pre_grad, self.W1[k]) for k in range(self.ctx * self.emb)]
        for pos, idx in enumerate(window):
            grow = self.dE[idx]
            base = pos * self.emb
            for e in range(self.emb):
                grow[e] += grad_x[base + e]

    def _zero_grads(self):
        for row in self.dE:
            for e in range(self.emb):
                row[e] = 0.0
        for row in self.dW1:
            for j in range(self.hidden):
                row[j] = 0.0
        for i in range(self.hidden):
            self.db1[i] = 0.0
        for row in self.dW2:
            for j in range(len(self.vocab)):
                row[j] = 0.0
        for j in range(len(self.vocab)):
            self.db2[j] = 0.0

    def _scale_grads(self, s):
        for row in self.dE:
            for e in range(self.emb):
                row[e] *= s
        for row in self.dW1:
            for j in range(self.hidden):
                row[j] *= s
        for i in range(self.hidden):
            self.db1[i] *= s
        for row in self.dW2:
            for j in range(len(self.vocab)):
                row[j] *= s
        for j in range(len(self.vocab)):
            self.db2[j] *= s

    def fit(self, text, epochs=12, lr=0.05, momentum=0.9, batch_size=32, verbose=True):
        data = [self.stoi[c] for c in text if c in self.stoi]
        opt = SGD(lr=lr, momentum=momentum)
        n = len(data) - self.ctx
        history = []
        for epoch in range(epochs):
            order = list(range(n))
            random.shuffle(order)
            total = 0.0
            self._zero_grads()
            count = 0
            for step in order:
                window = data[step:step + self.ctx]
                target = data[step + self.ctx]
                probs = self._forward(window)
                total += -math.log(max(probs[target], 1e-12))
                self._backward(window, target)
                count += 1
                if count == batch_size:
                    self._scale_grads(1.0 / count)
                    opt.step([(self.E, self.dE), (self.W1, self.dW1), (self.b1, self.db1),
                              (self.W2, self.dW2), (self.b2, self.db2)])
                    self._zero_grads()
                    count = 0
            if count:
                self._scale_grads(1.0 / count)
                opt.step([(self.E, self.dE), (self.W1, self.dW1), (self.b1, self.db1),
                          (self.W2, self.dW2), (self.b2, self.db2)])
                self._zero_grads()
            avg = total / max(n, 1)
            history.append(avg)
            if verbose:
                print(f"Epoche {epoch + 1:>3}/{epochs}  Loss: {avg:.4f}")
        return history

    def generate(self, prompt, length=200, temperature=0.7, seed=3):
        rng = random.Random(seed)
        window = [self.stoi.get(c, 0) for c in prompt[-self.ctx:]]
        window = [0] * (self.ctx - len(window)) + window
        out = list(prompt)
        for _ in range(length):
            probs = self._forward(window)
            scaled = [math.log(max(p, 1e-12)) / temperature for p in probs]
            m = max(scaled)
            exps = [math.exp(v - m) for v in scaled]
            s = sum(exps)
            r = rng.random() * s
            acc = 0.0
            nxt = 0
            for i, e in enumerate(exps):
                acc += e
                if r <= acc:
                    nxt = i
                    break
            out.append(self.itos[nxt])
            window = window[1:] + [nxt]
        return "".join(out)

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"vocab": self.vocab, "ctx": self.ctx, "emb": self.emb,
                       "hidden": self.hidden, "E": self.E, "W1": self.W1, "b1": self.b1,
                       "W2": self.W2, "b2": self.b2}, f)

    @classmethod
    def load(cls, path):
        with open(path, "r", encoding="utf-8") as f:
            d = json.load(f)
        m = cls(d["vocab"], d["ctx"], d["emb"], d["hidden"])
        m.E, m.W1, m.b1, m.W2, m.b2 = d["E"], d["W1"], d["b1"], d["W2"], d["b2"]
        return m


def main():
    vocab = sorted(set(CORPUS))
    model = CharLM(vocab)
    print(f"Code-KI: Vokabular={len(vocab)} Zeichen, Kontext={model.ctx}, "
          f"Parameter={model.n_params():,}")
    print(f"Training auf {len(CORPUS):,} Zeichen Python-Code...")
    model.fit(CORPUS)
    model.save("code_model.json")
    print("Modell gespeichert nach code_model.json")
    print("\n--- Generierter Code (Prompt: 'def ') ---")
    print(model.generate("def ", length=300, temperature=0.6))


if __name__ == "__main__":
    main()
