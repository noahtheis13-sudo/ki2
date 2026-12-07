import math
import random

from miniai import Sequential


def make_spirals(n_per_class=1000, noise=0.03, seed=42):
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
    X, Y = make_spirals(n_per_class=1000, noise=0.03)
    idx = list(range(len(X)))
    random.shuffle(idx)
    split = int(0.8 * len(X))
    Xtr = [X[i] for i in idx[:split]]
    Ytr = [Y[i] for i in idx[:split]]
    Xte = [X[i] for i in idx[split:]]
    Yte = [Y[i] for i in idx[split:]]
    model = Sequential.build([2, 32, 32, 2], ["relu", "relu", "softmax"], "cross_entropy")
    print(f"Training auf Spiralen-Datensatz ({len(Xtr)} Trainings-, {len(Xte)} Testproben, 2 Klassen)...")
    model.fit(Xtr, Ytr, epochs=300, lr=0.05, momentum=0.9, batch_size=32)
    print(f"Trainings-Genauigkeit: {model.accuracy(Xtr, Ytr) * 100:.2f}%")
    print(f"Test-Genauigkeit:      {model.accuracy(Xte, Yte) * 100:.2f}%")
    model.save("spiral_model.json")
    print("Modell gespeichert nach spiral_model.json")


if __name__ == "__main__":
    main()
