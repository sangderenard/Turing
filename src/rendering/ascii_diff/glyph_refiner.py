"""Fit extended glyph shortlists and their low-rank local appearance heads."""
from pathlib import Path

from fontTools.ttLib import TTFont
import numpy as np
from PIL import ImageFont

from .charset_ops import generate_variants

FANOUT = 16
WIDTH, HEIGHT = 5, 8


def extended_atlas():
    font_path = Path(__file__).with_name("consola.ttf")
    characters = "".join(map(chr, range(32, 127))) + bytes(range(128, 256)).decode("cp437")
    with TTFont(font_path) as font:
        cmap = font.getBestCmap()
        characters = "".join(c for c in characters if ord(c) in cmap)
    font = ImageFont.truetype(str(font_path), 8)
    normal = generate_variants(characters, [font], WIDTH, HEIGHT, 0)
    unique, labels, by_bytes = [], [], {}
    for reversed_ink in (False, True):
        for char, mask in zip(characters, normal):
            mask = 255 - mask if reversed_ink else mask
            key = mask.tobytes()
            if key not in by_bytes:
                by_bytes[key] = len(unique)
                labels.append({"char": char, "reversed": reversed_ink})
                unique.append(mask.ravel())
    return np.stack(unique), labels, by_bytes, len(characters)


def area_encoder(width=WIDTH, height=HEIGHT):
    """Two equal-width columns and four equal-height bands in the real glyph cell."""
    half = np.clip(width / 2 - np.arange(width), 0, 1)
    horizontal = np.stack((half, 1 - half)) / (width / 2)
    edges = np.arange(5) * height / 4
    vertical = np.stack([np.clip(np.minimum(np.arange(height)+1,edges[i+1])-np.maximum(np.arange(height),edges[i]),0,1)/(height/4) for i in range(4)])
    return np.einsum("ih,jw->hwij", vertical, horizontal).reshape(width * height, 8)


def nearest(values, centers):
    return (2 * values @ centers.T - (centers**2).sum(1)).argmax(1)


def calibration(rng, atlas, width=WIDTH, height=HEIGHT):
    """Isolated glyphs, mixtures, and randomly oriented intensity edges."""
    n = 2048
    glyph = atlas[rng.integers(len(atlas), size=n)] / 255
    mix = rng.random((n, 1))
    pair = atlas[rng.integers(len(atlas), size=n)] / 255
    blended = mix * glyph + (1 - mix) * pair
    y, x = np.mgrid[-1:1:complex(height), -1:1:complex(width)]
    angle = rng.uniform(0, 2 * np.pi, (n, 1))
    ramp = x.ravel() * np.cos(angle) + y.ravel() * np.sin(angle)
    offset = rng.uniform(-1.5, 1.5, (n, 1))
    slope = rng.uniform(.3, 10, (n, 1))
    edge = np.clip(.5 + (ramp - offset) * slope, 0, 1)
    low, high = rng.random((2, n, 1))
    return np.vstack((glyph, blended, low + (high - low) * edge, low + (high - low) * glyph))


def fit_axes(centers, weights, width):
    """Preserve mean coverage and learn the other directions from within-bin variation."""
    centered = centers - centers.mean(axis=1, keepdims=True)
    centered -= np.average(centered, axis=0, weights=weights)
    _, _, axes = np.linalg.svd(centered * np.sqrt(weights[:, None]), full_matrices=False)
    return np.column_stack((np.ones(8) / np.sqrt(8), axes[:width - 1].T))


def local_weights(areas, centers, projection):
    coords = centers @ projection
    return areas @ projection, 2 * coords.T, -(coords**2).sum(1)


def train_shortlists(atlas, areas, fast, coarse_ids, width=WIDTH, height=HEIGHT):
    """Count full-atlas winners by coarse decision on a fixed calibration distribution."""
    centers = atlas / 255 @ areas
    counts = np.zeros((len(coarse_ids), len(atlas)), dtype=np.int64)
    rng = np.random.default_rng(431)
    encoder, decoder, bias = fast
    for _ in range(12):
        patches = calibration(rng, atlas, width, height)
        gate = ((patches @ encoder) @ decoder + bias).argmax(1)
        np.add.at(counts, (gate, nearest(patches @ areas, centers)), 1)
    bins = []
    for coarse, row in zip(coarse_ids, counts):
        # Keep the incumbent as one candidate even for a rarely sampled route.
        ranked = np.argsort(-row, kind="stable")
        chosen=np.r_[coarse, ranked[ranked != coarse][:FANOUT - 1]]
        bins.append(np.pad(chosen,(0,FANOUT-len(chosen)),constant_values=coarse))
    return counts, np.array(bins)
