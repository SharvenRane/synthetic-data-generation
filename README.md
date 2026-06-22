# Synthetic Data Generation

A small, self contained toolkit for rendering procedural images from explicit
generative factors, then checking that a model trained on those images actually
recovers the factor you intended it to learn.

The motivation is simple. When you build a synthetic dataset to probe a model,
you want every image to come from factors you set on purpose: the shape of the
object, its color, its size, the background texture, and where it sits. If you
record those factors as labels, you can ask a downstream model to predict one of
them while the rest vary as nuisance. If the model lands well above chance, the
factor carries real signal and the generator did its job.

## What is inside

`src/generator.py` renders images with numpy only, so there are no image
library dependencies and every render is deterministic under a seed. The
generative factors are:

* shape: one of square, circle, triangle
* color: an index into a fixed four color palette
* size: the object radius in pixels
* texture: the background fill, one of flat, stripes, checker
* position: the center of the object on the canvas

`build_dataset` produces a labeled batch keyed on one target factor. Every other
factor is sampled freely, so the model has to ignore a lot of variation to find
the one you care about. Class balance is done by round robin so the labels stay
close to uniform.

`src/classifier.py` holds a tiny convolutional network and a plain training
loop. It is deliberately small. Its only purpose is to confirm that a chosen
factor is learnable, not to be a strong model. The network keeps a small 4 by 4
spatial grid before its linear head rather than collapsing everything to a single
vector, which matters because color and texture are readable from channel
statistics but shape depends on spatial arrangement.

## Usage

```python
from src.generator import build_dataset
from src.classifier import train_classifier, evaluate

ds = build_dataset(n=300, target="shape", image_size=28, seed=1)

# hold out a slice for evaluation
import numpy as np
idx = np.random.default_rng(0).permutation(len(ds))
k = int(len(ds) * 0.7)
tr, te = idx[:k], idx[k:]

model = train_classifier(
    ds.images[tr], ds.labels[tr], num_classes=ds.num_classes, epochs=12, seed=1
)
acc, preds = evaluate(model, ds.images[te], ds.labels[te])
print("held out accuracy", acc)
```

You can swap `target` for `"color"` or `"texture"` to probe a different factor.

## Rendering a single controlled image

```python
from src.generator import Factors, SyntheticImageGenerator

gen = SyntheticImageGenerator(image_size=32, seed=0)
img = gen.render(
    Factors(shape="circle", color_index=2, size=6, texture="checker", cx=16, cy=16)
)
# img is a float32 array of shape (3, 32, 32) in the range [0, 1]
```

To vary everything except the factor under test, pin it and let the rest sample:

```python
sample = gen.sample(fixed={"shape": 0})  # always a square, other factors random
label = sample.label_for("shape")
```

## Tests

The test suite covers two things. The generator tests check behavior of the
rendering: the requested color appears at the object center, a larger size
covers more pixels, a checker texture has structure where a flat one does not,
renders are deterministic under a seed, and a pinned factor is always honored.
The classifier tests train the tiny network on a held out split and assert that
each of shape, color, and texture is recovered above chance by a clear margin.

Run them with the project venv:

```
cd C:/Users/sharv/projects/synthetic-data-generation
C:/Users/sharv/.venvs/cv/Scripts/python.exe -m pytest tests/ -q
```

On a recent CPU run all 15 tests passed in under two seconds. The tests are
seeded, so the learnability checks are deterministic from one run to the next.

## Requirements

See `requirements.txt`. The core needs are numpy, torch, scikit-learn, and
pytest. Everything runs on CPU and nothing is downloaded at test time.
