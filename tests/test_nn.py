import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from miniai import Sequential


class TestNeuralNet(unittest.TestCase):
    def test_xor_learns(self):
        X = [[0.0, 0.0], [0.0, 1.0], [1.0, 0.0], [1.0, 1.0]]
        Y = [[1.0, 0.0], [0.0, 1.0], [0.0, 1.0], [1.0, 0.0]]
        model = Sequential.build([2, 8, 2], ["tanh", "softmax"], "cross_entropy")
        model.fit(X, Y, epochs=800, lr=0.1, momentum=0.0, batch_size=4, verbose=False)
        self.assertEqual(model.accuracy(X, Y), 1.0)

    def test_gradient_check(self):
        model = Sequential.build([3, 5, 2], ["tanh", "tanh"], "mse")
        x = [[0.3, -0.7, 1.2]]
        y = [[0.0, 1.0]]

        def loss():
            pred = model.forward(x)
            return sum((p - t) ** 2 for pr, tr in zip(pred, y) for p, t in zip(pr, tr))

        eps = 1e-6
        layer = model.layers[0]
        i, j = 1, 2
        orig = layer.W[i][j]
        layer.W[i][j] = orig + eps
        lp = loss()
        layer.W[i][j] = orig - eps
        lm = loss()
        layer.W[i][j] = orig
        numeric = (lp - lm) / (2 * eps)

        pred = model.forward(x)
        grad = [[2 * (p - t) for p, t in zip(pr, tr)] for pr, tr in zip(pred, y)]
        for l in reversed(model.layers):
            grad = l.backward(grad)
        analytic = layer.dW[i][j] * len(x)
        self.assertAlmostEqual(numeric, analytic, places=4)

    def test_save_load_roundtrip(self):
        model = Sequential.build([2, 4, 2], ["relu", "softmax"], "cross_entropy")
        x = [[0.5, -0.5]]
        before = model.predict_one(x[0])
        path = "test_model_tmp.json"
        model.save(path)
        loaded = Sequential.load(path)
        after = loaded.predict_one(x[0])
        os.remove(path)
        for a, b in zip(before, after):
            self.assertAlmostEqual(a, b, places=12)


if __name__ == "__main__":
    unittest.main()


class TestCodeAI(unittest.TestCase):
    def test_code_lm_learns(self):
        from codeai import CharLM, CORPUS
        vocab = sorted(set(CORPUS))
        model = CharLM(vocab)
        h = model.fit(CORPUS, epochs=3, lr=0.05, momentum=0.9, batch_size=32, verbose=False)
        self.assertLess(h[-1], h[0])
