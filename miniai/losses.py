import math


def mse(pred, target):
    total = 0.0
    count = 0
    for prow, trow in zip(pred, target):
        for p, t in zip(prow, trow):
            total += (p - t) ** 2
            count += 1
    return total / max(count, 1)


def mse_grad(pred, target):
    return [[2.0 * (p - t) for p, t in zip(prow, trow)]
            for prow, trow in zip(pred, target)]


def cross_entropy(pred, target):
    total = 0.0
    count = 0
    for prow, trow in zip(pred, target):
        for p, t in zip(prow, trow):
            if t > 0.0:
                total -= t * math.log(max(p, 1e-12))
        count += 1
    return total / max(count, 1)


def cross_entropy_grad(pred, target):
    return [[p - t for p, t in zip(prow, trow)]
            for prow, trow in zip(pred, target)]


LOSSES = {
    "mse": (mse, mse_grad),
    "cross_entropy": (cross_entropy, cross_entropy_grad),
}
