import math
import random

from miniai import Sequential


def make_spirals(n_per_class=400, noise=0.15, seed=42):
    rng = random.Random(seed)
    X, Y = [], []
    for cls in range(2):
        for _ in range(n_per_class):
            t = rng.uniform(0.0, 1.0) * 2.5 * math.pi
            r = t / (2.5 * math.pi)
            ang = t + cls * math.pi
            x = r * math.cos(ang) + rng.gauss(0.0, noise)
            y = r * math.sin(ang) + rng.gauss(0.0, noise)
            X.append([x, y])
            Y.append([1.0, 0.0] if cls == 0 else [0.0, 1.0])
    return X, Y


def main():
    random.seed(7)
    X, Y = make_spirals(n_per_class=400, noise=0.08)
    model = Sequential.build([2, 24, 24, 2], ["relu", "relu", "softmax"], "cross_entropy")
    print("Training auf Spiralen-Datensatz (800 Proben, 2 Klassen)...")
    model.fit(X, Y, epochs=200, lr=0.05, momentum=0.9, batch_size=32)
    acc = model.accuracy(X, Y)
    print(f"Trainings-Genauigkeit: {acc * 100:.2f}%")
    model.save("spiral_model.json")
    print("Modell gespeichert nach spiral_model.json")


if __name__ == "__main__":
    main()
