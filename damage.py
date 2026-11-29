"""Fine-grained (tile-level) damage assessment + uncertainty mapping.

How it works (all classic CV / ML, runs on CPU in about a second):

1. TILE FEATURES  – the photo is cut into ~40 px tiles. For every tile we measure six cues
                    that separate intact structure from rubble:
                    edges, cracks (morphological black-hat), roughness (Laplacian),
                    orientation disorder (entropy of gradient directions), contrast, dark voids.
2. SEVERITY       – weighted sum of the cues -> sigmoid -> damage score 0..1
                    (vegetation-heavy tiles are flagged as "non-built" and down-weighted).
3. MONTE CARLO    – the image is stress-tested with N random augmentations (exposure, gamma,
   UNCERTAINTY      blur, noise, grid shift). The spread of each tile's score across runs is its
                    epistemic-style uncertainty.
4. REGULARISATION – k-means groups tiles with similar cues; each score is pulled toward its
                    cluster mean and smoothed with neighbours (a cheap MRF-like prior).
5. PROBABILITIES  – score + spread -> probability of each class (No damage / Minor / Major /
                    Destroyed) -> predictive entropy. Final uncertainty mixes entropy and spread.

The constants below are the knobs to tune. To upgrade the prototype, replace `severity()` with a
trained model (e.g. a U-Net / SegFormer fine-tuned on the xBD dataset) and keep steps 3-5.
"""
from __future__ import annotations

import time
import warnings
import zlib

import cv2
import numpy as np
from scipy.special import ndtr
from sklearn.cluster import KMeans

CLASS_NAMES = ["No damage", "Minor", "Major", "Destroyed"]
FEATURE_NAMES = ["edges", "cracks", "roughness", "orientation disorder", "contrast", "dark voids"]

TILE_PX = 40          # target tile size in pixels (on the 960 px working image)
MC_RUNS = 12          # Monte-Carlo augmentation passes
WEIGHTS = np.array([0.22, 0.22, 0.16, 0.22, 0.10, 0.08], dtype=np.float32)
CENTER = 0.42         # severity value that maps to a 50 % damage score
SLOPE = 10.0          # steepness of the sigmoid
CLASS_EDGES = (0.25, 0.50, 0.75)   # score thresholds between the four classes
VEG_THRESHOLD = 0.55  # tiles with more vegetation than this are "non-built"
MIN_SIGMA = 0.05      # floor so a tile is never "perfectly certain"


# --------------------------------------------------------------------------- helpers
def grid_shape(h: int, w: int, tile_px: int = TILE_PX) -> tuple[int, int]:
    return max(4, int(round(h / tile_px))), max(4, int(round(w / tile_px)))


def _block_mean(m: np.ndarray, rows: int, cols: int) -> np.ndarray:
    """Average a per-pixel map into a rows x cols grid of tiles."""
    return cv2.resize(m.astype(np.float32), (cols, rows), interpolation=cv2.INTER_AREA)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


# --------------------------------------------------------------------------- step 1
def tile_features(bgr: np.ndarray, rows: int, cols: int) -> tuple[np.ndarray, np.ndarray]:
    """Return (features[rows, cols, 6], vegetation_fraction[rows, cols])."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    smooth = cv2.GaussianBlur(gray, (3, 3), 0)

    edges = cv2.Canny(smooth, 70, 160).astype(np.float32) / 255.0

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    blackhat = cv2.morphologyEx(smooth, cv2.MORPH_BLACKHAT, kernel)
    cracks = (blackhat > 22).astype(np.float32)

    lap = cv2.Laplacian(smooth, cv2.CV_32F, ksize=3)

    gx = cv2.Sobel(smooth, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(smooth, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.sqrt(gx * gx + gy * gy)
    angle = np.arctan2(gy, gx) % np.pi
    bins = np.minimum((angle / np.pi * 8).astype(np.int32), 7)
    hist = np.stack([_block_mean(mag * (bins == b), rows, cols) for b in range(8)], axis=-1)
    p = hist / (hist.sum(axis=-1, keepdims=True) + 1e-6)
    entropy = -(p * np.log(p + 1e-9)).sum(axis=-1) / np.log(8)
    presence = np.tanh(_block_mean(mag, rows, cols) / 25.0)

    gf = smooth.astype(np.float32)
    mean = _block_mean(gf, rows, cols)
    var = np.maximum(_block_mean(gf * gf, rows, cols) - mean * mean, 0.0)

    blue, green, red = (c.astype(np.float32) for c in cv2.split(bgr))
    vegetation = _block_mean(((2 * green - red - blue) > 20).astype(np.float32), rows, cols)

    feats = np.stack(
        [
            np.tanh(_block_mean(edges, rows, cols) * 6.0),                 # edges
            np.tanh(_block_mean(cracks, rows, cols) * 10.0),               # cracks
            np.tanh(np.sqrt(_block_mean(lap * lap, rows, cols)) / 25.0),   # roughness
            entropy * presence,                                            # orientation disorder
            np.clip(np.sqrt(var) / 64.0, 0.0, 1.0),                        # contrast
            np.tanh(_block_mean((gray < 45).astype(np.float32), rows, cols) * 4.0),  # dark voids
        ],
        axis=-1,
    )
    return feats.astype(np.float32), vegetation


# --------------------------------------------------------------------------- step 2
def severity(feats: np.ndarray, vegetation: np.ndarray) -> np.ndarray:
    z = feats @ WEIGHTS
    return z * (1.0 - 0.5 * np.clip(vegetation, 0.0, 1.0))


# --------------------------------------------------------------------------- step 3
def _augment(img: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """One random 'what if the photo were slightly different' version of the image."""
    h, w = img.shape[:2]
    out = img.astype(np.float32) * rng.uniform(0.85, 1.15) + rng.uniform(-12, 12)   # exposure
    out = 255.0 * np.clip(out / 255.0, 0.0, 1.0) ** rng.uniform(0.85, 1.18)         # gamma
    if rng.random() < 0.3:
        out = cv2.GaussianBlur(out, (3, 3), 0)                                       # soft focus
    out += rng.normal(0.0, rng.uniform(0.0, 5.0), out.shape).astype(np.float32)      # sensor noise
    dx, dy = (int(v) for v in rng.integers(-10, 11, size=2))                         # tile-grid shift
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    out = cv2.warpAffine(out, m, (w, h), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_REFLECT)
    return np.clip(out, 0, 255).astype(np.uint8)


# --------------------------------------------------------------------------- step 4
def _masked_blur(a: np.ndarray, mask: np.ndarray) -> np.ndarray:
    m = mask.astype(np.float32)
    num = cv2.blur(a * m, (3, 3), borderType=cv2.BORDER_REFLECT)
    den = cv2.blur(m, (3, 3), borderType=cv2.BORDER_REFLECT)
    return np.where(den > 1e-3, num / np.maximum(den, 1e-3), a)


def regularise(score: np.ndarray, feats: np.ndarray, built: np.ndarray) -> np.ndarray:
    rows, cols = score.shape
    flat = score.ravel().copy()
    idx = np.flatnonzero(built.ravel())
    if len(idx) >= 16:
        x = feats.reshape(-1, feats.shape[-1])[idx]
        k = int(min(4, len(idx) // 4))
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            labels = KMeans(n_clusters=k, n_init=3, random_state=0).fit_predict(x)
        cluster_mean = np.array([flat[idx][labels == c].mean() if np.any(labels == c) else 0 for c in range(k)])
        flat[idx] = 0.7 * flat[idx] + 0.3 * cluster_mean[labels]
    out = flat.reshape(rows, cols)
    return 0.6 * out + 0.4 * _masked_blur(out, built)


# --------------------------------------------------------------------------- step 5
def class_probabilities(score: np.ndarray, sigma: np.ndarray) -> np.ndarray:
    """P(class | score, sigma) treating the true score as Normal(score, sigma)."""
    edges = np.array([-np.inf, *CLASS_EDGES, np.inf])
    sig = np.maximum(sigma, MIN_SIGMA)[..., None]
    cdf = ndtr((edges[None, None, :] - score[..., None]) / sig)
    return np.clip(np.diff(cdf, axis=-1), 0.0, 1.0)


# --------------------------------------------------------------------------- main entry
def assess(bgr: np.ndarray, tile_px: int = TILE_PX, runs: int = MC_RUNS) -> dict:
    h, w = bgr.shape[:2]
    rows, cols = grid_shape(h, w, tile_px)
    timings: dict[str, float] = {}

    t = time.perf_counter()
    feats, veg = tile_features(bgr, rows, cols)
    z0 = severity(feats, veg)
    built = veg < VEG_THRESHOLD
    timings["features"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    rng = np.random.default_rng(zlib.crc32(np.ascontiguousarray(bgr[::16, ::16]).tobytes()))
    stack = [z0]
    for _ in range(runs):
        f_i, v_i = tile_features(_augment(bgr, rng), rows, cols)
        stack.append(severity(f_i, v_i))
    scores = _sigmoid(SLOPE * (np.stack(stack) - CENTER))
    raw_mean = 0.5 * scores[0] + 0.5 * scores[1:].mean(axis=0)   # clean pass + augmented passes
    raw_std = scores.std(axis=0)
    timings["mc"] = (time.perf_counter() - t) * 1000

    t = time.perf_counter()
    score = np.clip(regularise(raw_mean, feats, built), 0.0, 1.0)
    sigma = np.sqrt(raw_std**2 + np.abs(score - raw_mean) ** 2)
    probs = class_probabilities(score, sigma)
    cls = probs.argmax(axis=-1)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=-1) / np.log(len(CLASS_NAMES))
    unc = np.clip(0.65 * entropy + 0.35 * np.minimum(1.0, sigma / 0.15), 0.0, 1.0)
    driver = (feats * WEIGHTS).argmax(axis=-1)
    timings["fuse"] = (time.perf_counter() - t) * 1000

    return {
        "rows": rows,
        "cols": cols,
        "score": score,
        "sigma": sigma,
        "cls": cls,
        "unc": unc,
        "built": built,
        "driver": driver,
        "timings": timings,
    }
