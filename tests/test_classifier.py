import numpy as np
import torch

from src.classifier import TinyClassifier, evaluate, train_classifier
from src.generator import build_dataset


def _split(ds, frac=0.7):
    n = len(ds)
    rng = np.random.default_rng(0)
    idx = rng.permutation(n)
    k = int(n * frac)
    tr, te = idx[:k], idx[k:]
    return (ds.images[tr], ds.labels[tr]), (ds.images[te], ds.labels[te])


def test_forward_shapes():
    model = TinyClassifier(num_classes=3)
    x = torch.zeros(5, 3, 32, 32)
    out = model(x)
    assert out.shape == (5, 3)


def test_learns_shape_factor_above_chance():
    ds = build_dataset(n=300, target="shape", image_size=28, seed=1)
    (xtr, ytr), (xte, yte) = _split(ds)
    model = train_classifier(xtr, ytr, num_classes=ds.num_classes, epochs=10, seed=1)
    acc, _ = evaluate(model, xte, yte)
    chance = 1.0 / ds.num_classes
    assert acc > chance + 0.15, f"shape accuracy {acc:.3f} not above chance {chance:.3f}"


def test_learns_color_factor_above_chance():
    ds = build_dataset(n=300, target="color", image_size=28, seed=2)
    (xtr, ytr), (xte, yte) = _split(ds)
    model = train_classifier(xtr, ytr, num_classes=ds.num_classes, epochs=10, seed=2)
    acc, _ = evaluate(model, xte, yte)
    chance = 1.0 / ds.num_classes
    assert acc > chance + 0.15, f"color accuracy {acc:.3f} not above chance {chance:.3f}"


def test_predictions_have_expected_label_range():
    ds = build_dataset(n=120, target="texture", image_size=28, seed=3)
    (xtr, ytr), (xte, yte) = _split(ds)
    model = train_classifier(xtr, ytr, num_classes=ds.num_classes, epochs=6, seed=3)
    _, preds = evaluate(model, xte, yte)
    assert preds.min() >= 0
    assert preds.max() < ds.num_classes
    assert preds.shape[0] == xte.shape[0]
