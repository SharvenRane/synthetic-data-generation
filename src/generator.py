"""Procedural synthetic image generation with independently controllable factors.

Each image is rendered from a small set of generative factors:

    shape      : one of {square, circle, triangle}
    color      : an RGB hue drawn from a small palette
    size       : the radius of the object in pixels
    texture    : a background fill pattern {flat, stripes, checker}
    position   : the (x, y) center of the object

The point of the module is that every factor is set explicitly and recorded on
the returned label, so a downstream model can be asked to recover one chosen
factor while the others vary as nuisance.  Rendering is done with numpy only so
there are no external image dependencies and everything stays deterministic
under a seed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


SHAPES: Tuple[str, ...] = ("square", "circle", "triangle")
TEXTURES: Tuple[str, ...] = ("flat", "stripes", "checker")

# A small fixed palette so the "color" factor is a clean categorical variable.
PALETTE: Tuple[Tuple[float, float, float], ...] = (
    (0.90, 0.20, 0.20),  # red
    (0.20, 0.70, 0.30),  # green
    (0.25, 0.45, 0.95),  # blue
    (0.95, 0.80, 0.15),  # yellow
)


@dataclass
class Factors:
    """The generative factors that fully determine one image."""

    shape: str
    color_index: int
    size: int
    texture: str
    cx: int
    cy: int

    def as_dict(self) -> Dict[str, int]:
        return {
            "shape": SHAPES.index(self.shape),
            "color": self.color_index,
            "size": self.size,
            "texture": TEXTURES.index(self.texture),
            "cx": self.cx,
            "cy": self.cy,
        }


@dataclass
class Sample:
    """One rendered image together with its generative factors."""

    image: np.ndarray  # shape (3, H, W), float32 in [0, 1]
    factors: Factors

    def label_for(self, factor: str) -> int:
        """Return the integer class label for a chosen factor name."""
        return self.factors.as_dict()[factor]


def _background(rng: np.random.Generator, texture: str, h: int, w: int) -> np.ndarray:
    """Render a background pattern as an (3, H, W) array of grey tones."""
    base = rng.uniform(0.15, 0.35)
    img = np.full((h, w), base, dtype=np.float32)
    if texture == "stripes":
        period = 4
        cols = (np.arange(w) // period) % 2
        img = img + cols[None, :].astype(np.float32) * 0.25
    elif texture == "checker":
        period = 4
        rows = (np.arange(h) // period) % 2
        cols = (np.arange(w) // period) % 2
        board = (rows[:, None] ^ cols[None, :]).astype(np.float32)
        img = img + board * 0.25
    # flat leaves img as a constant tone.
    img = np.clip(img, 0.0, 1.0)
    return np.repeat(img[None, ...], 3, axis=0)


def _shape_mask(shape: str, size: int, cx: int, cy: int, h: int, w: int) -> np.ndarray:
    """Boolean (H, W) mask of pixels covered by the object."""
    ys = np.arange(h)[:, None]
    xs = np.arange(w)[None, :]
    if shape == "square":
        return (np.abs(xs - cx) <= size) & (np.abs(ys - cy) <= size)
    if shape == "circle":
        return (xs - cx) ** 2 + (ys - cy) ** 2 <= size**2
    if shape == "triangle":
        # Upward pointing isosceles triangle with apex at (cx, cy - size).
        dy = ys - (cy - size)
        # height of the triangle is 2*size; half width grows linearly with dy.
        inside_height = (dy >= 0) & (dy <= 2 * size)
        half_width = np.clip(dy, 0, 2 * size) * 0.5
        inside_width = np.abs(xs - cx) <= half_width
        return inside_height & inside_width
    raise ValueError(f"unknown shape {shape!r}")


class SyntheticImageGenerator:
    """Render images from explicit factors, or sample factors at random.

    Parameters
    ----------
    image_size:
        Side length of the square image in pixels.
    seed:
        Seed for the internal random generator.  Renders are deterministic for a
        fixed seed and call order.
    """

    def __init__(self, image_size: int = 32, seed: int = 0):
        if image_size < 12:
            raise ValueError("image_size must be at least 12")
        self.image_size = int(image_size)
        self.rng = np.random.default_rng(seed)

    # -- rendering -----------------------------------------------------------
    def render(self, factors: Factors) -> np.ndarray:
        """Render the given factors into an image array (3, H, W) float32."""
        h = w = self.image_size
        if factors.color_index < 0 or factors.color_index >= len(PALETTE):
            raise ValueError("color_index out of range")
        if factors.shape not in SHAPES:
            raise ValueError(f"unknown shape {factors.shape!r}")
        if factors.texture not in TEXTURES:
            raise ValueError(f"unknown texture {factors.texture!r}")

        img = _background(self.rng, factors.texture, h, w)
        mask = _shape_mask(factors.shape, factors.size, factors.cx, factors.cy, h, w)
        color = np.asarray(PALETTE[factors.color_index], dtype=np.float32)
        for c in range(3):
            channel = img[c]
            channel[mask] = color[c]
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    # -- factor sampling -----------------------------------------------------
    def sample_factors(
        self,
        fixed: Optional[Dict[str, int]] = None,
    ) -> Factors:
        """Draw a random set of factors, optionally pinning some of them.

        ``fixed`` maps a factor name to an integer index (the same encoding used
        by :meth:`Sample.label_for`).  Pinning a factor lets the caller control
        the variable a classifier is meant to learn while the rest act as noise.
        """
        fixed = fixed or {}
        # The object radius spans roughly a fifth to a third of the canvas so
        # the shape outline has enough pixels to be distinguishable, while still
        # varying enough to act as nuisance for non size targets.
        size_lo = max(2, self.image_size // 5)
        size_hi = max(size_lo + 1, self.image_size // 3)
        # Keep the center far enough from the edge that the largest object fits.
        margin = size_hi + 1

        def pick_shape() -> str:
            if "shape" in fixed:
                return SHAPES[fixed["shape"]]
            return SHAPES[self.rng.integers(len(SHAPES))]

        def pick_texture() -> str:
            if "texture" in fixed:
                return TEXTURES[fixed["texture"]]
            return TEXTURES[self.rng.integers(len(TEXTURES))]

        def pick_color() -> int:
            if "color" in fixed:
                return int(fixed["color"])
            return int(self.rng.integers(len(PALETTE)))

        def pick_size() -> int:
            if "size" in fixed:
                return int(fixed["size"])
            return int(self.rng.integers(size_lo, size_hi + 1))

        shape = pick_shape()
        texture = pick_texture()
        color = pick_color()
        size = pick_size()

        lo = margin
        hi = self.image_size - margin
        if "cx" in fixed:
            cx = int(fixed["cx"])
        else:
            cx = int(self.rng.integers(lo, hi))
        if "cy" in fixed:
            cy = int(fixed["cy"])
        else:
            cy = int(self.rng.integers(lo, hi))

        return Factors(
            shape=shape,
            color_index=color,
            size=size,
            texture=texture,
            cx=cx,
            cy=cy,
        )

    def sample(self, fixed: Optional[Dict[str, int]] = None) -> Sample:
        """Sample factors (optionally pinned) and render the matching image."""
        factors = self.sample_factors(fixed)
        return Sample(image=self.render(factors), factors=factors)


@dataclass
class SyntheticDataset:
    """A labeled batch of synthetic images keyed on one target factor.

    ``images`` is an array of shape (N, 3, H, W) and ``labels`` is the integer
    class for the chosen ``target`` factor of each image.  ``samples`` keeps the
    full :class:`Sample` objects so every other factor remains inspectable.
    """

    images: np.ndarray
    labels: np.ndarray
    target: str
    samples: List[Sample] = field(default_factory=list)

    @property
    def num_classes(self) -> int:
        return int(self.labels.max()) + 1 if self.labels.size else 0

    def __len__(self) -> int:
        return int(self.images.shape[0])


def build_dataset(
    n: int,
    target: str,
    image_size: int = 32,
    seed: int = 0,
    balance: bool = True,
) -> SyntheticDataset:
    """Generate ``n`` images where ``target`` is the factor a model should learn.

    Every factor except ``target`` is sampled freely, so the model has to ignore
    a lot of nuisance variation.  When ``balance`` is set the target classes are
    drawn in round robin so the labels are close to uniform.
    """
    valid_targets = {"shape", "color", "texture"}
    if target not in valid_targets:
        raise ValueError(
            f"target must be one of {sorted(valid_targets)}, got {target!r}"
        )

    gen = SyntheticImageGenerator(image_size=image_size, seed=seed)

    if target == "shape":
        n_classes = len(SHAPES)
    elif target == "color":
        n_classes = len(PALETTE)
    else:
        n_classes = len(TEXTURES)

    images: List[np.ndarray] = []
    labels: List[int] = []
    samples: List[Sample] = []
    for i in range(n):
        if balance:
            cls = i % n_classes
        else:
            cls = int(gen.rng.integers(n_classes))
        sample = gen.sample(fixed={target: cls})
        images.append(sample.image)
        labels.append(sample.label_for(target))
        samples.append(sample)

    return SyntheticDataset(
        images=np.stack(images).astype(np.float32),
        labels=np.asarray(labels, dtype=np.int64),
        target=target,
        samples=samples,
    )
