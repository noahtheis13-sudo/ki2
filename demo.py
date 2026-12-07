import sys

from miniai import Sequential


def ascii_map(model, width=41, height=21):
    lines = []
    for row in range(height):
        y = 1.2 - (2.4 * row / (height - 1))
        line = ""
        for col in range(width):
            x = -1.2 + (2.4 * col / (width - 1))
            p = model.predict_one([x, y])
            line += "#" if p[0] >= p[1] else "."
        lines.append(line)
    return "\n".join(lines)


def main():
    model = Sequential.load("spiral_model.json")
    print("KI geladen. Gib Koordinaten ein (z.B. '0.5 -0.3'), 'plot' für Karte, 'quit' zum Beenden.")
    while True:
        try:
            cmd = input("> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if cmd in ("quit", "exit", ""):
            break
        if cmd == "plot":
            print(ascii_map(model))
            continue
        try:
            x, y = [float(v) for v in cmd.split()]
        except ValueError:
            print("Bitte zwei Zahlen eingeben, z.B. '0.5 -0.3'")
            continue
        p = model.predict_one([x, y])
        label = "Klasse 0 (#)" if p[0] >= p[1] else "Klasse 1 (.)"
        print(f"P(Klasse 0)={p[0]:.3f}  P(Klasse 1)={p[1]:.3f}  -> {label}")


if __name__ == "__main__":
    main()
