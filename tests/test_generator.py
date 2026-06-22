import numpy as np
import pytest

from src.generator import (
    PALETTE,
    SHAPES,
    TEXTURES,
    Factors,
    SyntheticImageGenerator,
    build_dataset,
)


def test_render_shape_and_range():
    gen = SyntheticImageGenerator(image_size=32, seed=1)
    f = Factors(shape="circle", color_index=2, size=6, texture="flat", cx=16, cy=16)
    img = gen.render(f)
    assert img.shape == (3, 32, 32)
    assert img.dtype == np.float32
    assert img.min() >= 0.0 and img.max() <= 1.0


def test_object_uses_requested_color():
    gen = SyntheticImageGenerator(image_size=32, seed=2)
    f = Factors(shape="square", color_index=0, size=6, texture="flat", cx=16, cy=16)
    img = gen.render(f)
    color = np.asarray(PALETTE[0], dtype=np.float32)
    center = img[:, 16, 16]
    assert np.allclose(center, color, atol=1e-5)


def test_size_factor_changes_object_area():
    gen = SyntheticImageGenerator(image_size=48, seed=3)
    small = gen.render(
        Factors(shape="circle", color_index=1, size=4, texture="flat", cx=24, cy=24)
    )
    big = gen.render(
        Factors(shape="circle", color_index=1, size=10, texture="flat", cx=24, cy=24)
    )
    color = np.asarray(PALETTE[1], dtype=np.float32).reshape(3, 1, 1)
    small_area = np.all(np.isclose(small, color, atol=1e-5), axis=0).sum()
    big_area = np.all(np.isclose(big, color, atol=1e-5), axis=0).sum()
    assert big_area > small_area


def test_texture_changes_background():
    gen = SyntheticImageGenerator(image_size=32, seed=4)
    flat = gen.render(
        Factors(shape="square", color_index=0, size=3, texture="flat", cx=16, cy=16)
    )
    checker = gen.render(
        Factors(shape="square", color_index=0, size=3, texture="checker", cx=16, cy=16)
    )
    # Background corner pixels should differ in variance between flat and checker.
    flat_corner = flat[0, :8, :8]
    checker_corner = checker[0, :8, :8]
    assert flat_corner.std() < 1e-6
    assert checker_corner.std() > 1e-3


def test_determinism_for_fixed_seed():
    g1 = SyntheticImageGenerator(image_size=24, seed=7)
    g2 = SyntheticImageGenerator(image_size=24, seed=7)
    a = g1.sample(fixed={"shape": 0})
    b = g2.sample(fixed={"shape": 0})
    assert np.array_equal(a.image, b.image)
    assert a.factors == b.factors


def test_fixed_factor_is_honored():
    gen = SyntheticImageGenerator(image_size=32, seed=11)
    for _ in range(20):
        s = gen.sample(fixed={"shape": SHAPES.index("triangle")})
        assert s.factors.shape == "triangle"
        assert s.label_for("shape") == SHAPES.index("triangle")


def test_build_dataset_shapes_and_labels():
    ds = build_dataset(n=24, target="color", image_size=28, seed=5)
    assert ds.images.shape == (24, 3, 28, 28)
    assert ds.labels.shape == (24,)
    assert ds.target == "color"
    assert ds.num_classes == len(PALETTE)
    # Labels must be within valid range for the target factor.
    assert ds.labels.min() >= 0
    assert ds.labels.max() < len(PALETTE)


def test_build_dataset_balance_is_roughly_uniform():
    ds = build_dataset(n=60, target="shape", image_size=28, seed=9, balance=True)
    counts = np.bincount(ds.labels, minlength=len(SHAPES))
    # With round robin balancing each class appears 20 times.
    assert counts.tolist() == [20, 20, 20]


def test_invalid_target_raises():
    with pytest.raises(ValueError):
        build_dataset(n=4, target="position")


def test_invalid_color_index_raises():
    gen = SyntheticImageGenerator(image_size=32, seed=0)
    with pytest.raises(ValueError):
        gen.render(
            Factors(shape="square", color_index=99, size=4, texture="flat", cx=16, cy=16)
        )


def test_factors_as_dict_encoding():
    f = Factors(shape="triangle", color_index=3, size=5, texture="stripes", cx=10, cy=12)
    d = f.as_dict()
    assert d["shape"] == SHAPES.index("triangle")
    assert d["color"] == 3
    assert d["texture"] == TEXTURES.index("stripes")
    assert d["cx"] == 10 and d["cy"] == 12
