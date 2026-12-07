import random


def zeros(rows, cols):
    return [[0.0] * cols for _ in range(rows)]


def random_matrix(rows, cols, scale=1.0):
    return [[random.uniform(-scale, scale) for _ in range(cols)] for _ in range(rows)]


def matmul(a, b):
    rows, inner, cols = len(a), len(b), len(b[0])
    out = [[0.0] * cols for _ in range(rows)]
    for i in range(rows):
        ai = a[i]
        oi = out[i]
        for k in range(inner):
            aik = ai[k]
            if aik == 0.0:
                continue
            bk = b[k]
            for j in range(cols):
                oi[j] += aik * bk[j]
    return out


def transpose(a):
    return [list(col) for col in zip(*a)]


def add(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def sub(a, b):
    return [[x - y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def scale(a, s):
    return [[x * s for x in row] for row in a]


def hadamard(a, b):
    return [[x * y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def apply(a, fn):
    return [[fn(x) for x in row] for row in a]


def he_init(rows, cols):
    std = (2.0 / rows) ** 0.5
    return [[random.gauss(0.0, std) for _ in range(cols)] for _ in range(rows)]
