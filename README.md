# MiniAI – eine KI von Grund auf

Ein komplettes neuronales Netz, implementiert **ohne jegliche externe Bibliotheken** –
nur reines Python (Standardbibliothek). Enthalten sind alle Bausteine einer modernen KI:
Schichten, Aktivierungsfunktionen, Verlustfunktionen, Backpropagation und SGD-Optimierer
mit Momentum.

## Projektstruktur

```
ki-von-grund-auf/
├── miniai/
│   ├── matrix.py    # Matrix-Operationen (Multiplikation, Transponieren, ...)
│   ├── layers.py    # Dense-Schicht + Aktivierungen (ReLU, Sigmoid, Tanh, Softmax)
│   ├── losses.py    # MSE und Kreuzentropie samt Gradienten
│   ├── optim.py     # SGD mit optionalem Momentum
│   └── model.py     # Sequential-Modell: forward, backward, fit, save/load
├── train.py         # Trainiert das Netz auf einem Spiralen-Datensatz
├── demo.py          # Interaktive Demo: Vorhersagen + ASCII-Entscheidungskarte
├── codeai.py        # Code-KI: Buchstaben-Sprachmodell (reines Python), generiert Python-Code
├── bigcode.py       # Mini-GPT in PyTorch: ~85 Mio. Parameter, lernt Python-Code (GPU empfohlen)
├── miniai-rs/       # Rust-Port der MiniAI (ohne externe Crates, ~99% Test-Genauigkeit)
├── requirements.txt # Abhängigkeiten für bigcode.py (torch)
└── tests/test_nn.py # XOR-Lernen, Gradientenprüfung, Save/Load, Code-KI
```

## Schnellstart

```bash
cd ki-von-grund-auf
python3 train.py                          # trainiert und speichert spiral_model.json
python3 demo.py                           # interaktive Demo
python3 codeai.py                         # trainiert die Code-KI (reines Python) und generiert Code
pip install -r requirements.txt           # nur für bigcode.py nötig
python bigcode.py                         # Mini-GPT (~85 Mio. Parameter) trainieren + Code generieren
python3 -m unittest discover -s tests     # Tests ausführen

# Rust-Version (Cargo installieren, dann):
cd miniai-rs
cargo run --release                       # trainiert in Rust, ~99% Test-Genauigkeit
```

In der Demo: zwei Zahlen eingeben (z. B. `0.6 0.1`) für eine Vorhersage,
`plot` für die ASCII-Karte der gelernten Entscheidungsgrenze, `quit` zum Beenden.

## Wie es funktioniert

1. **Vorwärts:** Jeder Dense-Layer berechnet `z = x·W + b` und wendet die
   Aktivierungsfunktion an.
2. **Verlust:** Kreuzentropie vergleicht Vorhersage (Softmax) mit dem Ziel.
3. **Rückwärts (Backpropagation):** Kettenregel rückwärts durch alle Schichten;
   jede Schicht berechnet Gradienten für `W`, `b` und die Eingabe.
4. **Optimierung:** SGD mit Momentum aktualisiert die Gewichte.

Das Training erreicht auf dem Spiralen-Datensatz ca. **99 % Genauigkeit** (getrennter Test-Datensatz).
Die Tests prüfen u. a. per numerischer Gradientenprüfung, dass die selbst
implementierte Backpropagation mathematisch korrekt ist.

## Mini-GPT (großes Modell)

`bigcode.py` ist ein decoder-only Transformer (Architektur echter LLMs) mit ca.
**85 Millionen Parametern** – trainiert auf Python-Code, generiert eigenen Code.
Läuft auf CPU (langsam) oder GPU (schnell, `cuda` wird automatisch erkannt):

```bash
pip install -r requirements.txt
python bigcode.py                          # Standard: ~85 Mio. Parameter, 2000 Schritte
python bigcode.py --steps 500 --d-model 384 --layers 6   # kleinere Variante
```

## Eigenes Netz bauen

```python
from miniai import Sequential

model = Sequential.build([2, 32, 32, 2], ["relu", "relu", "softmax"], "cross_entropy")
model.fit(X, Y, epochs=300, lr=0.05, momentum=0.9, batch_size=32)
print(model.predict_one([0.6, 0.1]))   # Wahrscheinlichkeiten pro Klasse
model.save("mein_modell.json")
```
