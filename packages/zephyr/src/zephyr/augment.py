from dataclasses import dataclass

import cv2
import numpy as np


@dataclass(frozen=True)
class AugmentConfig:
    """Augmentation strengths.  Every field at its default is a no-op.

    Attributes
    ----------
    select_jitter:
        Maximum perturbation, in selection-grid units, applied independently to
        each input frame's position (its timestamp moves with it).
    shift_px:
        Maximum spatial translation in pixels, drawn uniformly per axis.  Guards
        against the model keying on the crop's absolute position.
    scale:
        Maximum fractional zoom (``0.1`` draws 0.9 to 1.1), drawn uniformly, one per
        window about the crop centre with the edge pixels repeated.  Covers camera
        distance.
    rotation:
        Maximum rotation in degrees, drawn uniformly per window and applied with the
        zoom about the crop centre.  Covers head tilt and camera mounting.
    blur:
        Maximum Gaussian blur sigma in pixels, drawn uniformly per window.  Covers
        focus and optics that differ between rigs.
    brightness / contrast:
        Fractional deviations from 1.0.
    noise:
        Standard deviation of additive Gaussian noise, in uint8 code units,
        applied before standardisation.
    flip:
        Horizontal mirror probability, drawn once per window.  Off here (no-op
        default); training's default (``config.Augmentation``) mirrors half the
        windows, so a network also reads the side of the animal its camera never
        sees, as another rig's camera may.  Set 0 to train one view only.
    shear:
        Maximum shear in degrees, drawn uniformly and independently along x and y.
    aspect:
        Maximum anisotropic stretch: the width/height ratio is drawn log-uniformly in
        ``exp(±aspect)`` (``0.2`` is 0.82 to 1.22), the area kept.  With *shear* and
        *perspective*, it covers a camera seeing the face from another angle.
    perspective:
        Maximum displacement of each corner, as a fraction of the crop's side, drawn
        uniformly per corner and axis: a random homography, as from a camera tilted
        out of the image plane.
    resample:
        Maximum loss of resolution: each window is shrunk by a factor drawn uniformly
        in ``[1 - resample, 1]`` and brought back to its size.  Covers a crop that
        sees the nose at fewer pixels (a farther camera, a smaller frame).
    illumination:
        Maximum amplitude, as a fraction of the gray range, of a linear brightness
        gradient across the crop in a random direction.  Covers uneven IR lighting.

    Every geometric draw (zoom, rotation, shear, aspect, perspective, shift, flip) is
    made once per window and applied to all of its frames: the animal is head-fixed,
    so the camera's view of it does not change within a window.  So are the
    photometric ones; only the additive noise differs from frame to frame, as it does
    in a video.
    """

    select_jitter: float = 0.0
    shift_px: int = 0
    scale: float = 0.0
    rotation: float = 0.0
    blur: float = 0.0
    brightness: float = 0.0
    contrast: float = 0.0
    noise: float = 0.0
    flip: float = 0.0
    shear: float = 0.0
    aspect: float = 0.0
    perspective: float = 0.0
    resample: float = 0.0
    illumination: float = 0.0

    @property
    def enabled(self) -> bool:
        return (
            self.select_jitter > 0
            or self.shift_px > 0
            or self.scale > 0
            or self.rotation > 0
            or self.blur > 0
            or self.brightness > 0
            or self.contrast > 0
            or self.noise > 0
            or self.flip > 0
            or self.warps
            or self.resample > 0
            or self.illumination > 0
        )

    @property
    def warps(self) -> bool:
        """Whether a knob beyond zoom and rotation bends the crop (one homography)."""
        return self.shear > 0 or self.aspect > 0 or self.perspective > 0


def gather_positions(
    x: np.ndarray, positions: np.ndarray, dtype: type = np.float32
) -> np.ndarray:
    """Linearly interpolate *x* along axis 0 at fractional *positions*.

    Exact integer positions take a plain gather (no interpolation cost).
    """
    n_in = x.shape[0]
    positions = np.clip(positions, 0.0, n_in - 1)
    lo = np.floor(positions).astype(np.intp)
    weight = positions - lo
    if not weight.any():
        return x[lo].astype(dtype)

    hi = np.minimum(lo + 1, n_in - 1)
    # Broadcast the weight over whatever trailing axes the array has.
    weight = weight.astype(dtype).reshape(-1, *([1] * (x.ndim - 1)))
    left = x[lo].astype(dtype)
    right = x[hi].astype(dtype)
    return left * (1.0 - weight) + right * weight


def jitter_positions(
    positions: np.ndarray, rng: np.random.Generator, amount: float
) -> np.ndarray:
    """Perturb each selection position independently; re-sorted to stay monotonic."""
    if amount <= 0:
        return positions
    return np.sort(positions + rng.uniform(-amount, amount, size=positions.shape))


def zoom(block: np.ndarray, factor: float, angle: float = 0.0) -> np.ndarray:
    """Zoom (and rotate by *angle* degrees) every frame of a ``(T, C, H, W)`` block
    about its centre."""
    height, width = block.shape[2:]
    matrix = cv2.getRotationMatrix2D(((width - 1) / 2, (height - 1) / 2), angle, factor)
    out = np.empty_like(block)
    for t in range(block.shape[0]):
        frame = np.ascontiguousarray(block[t].transpose(1, 2, 0))  # H, W, C
        warped = cv2.warpAffine(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out[t] = warped.reshape(height, width, -1).transpose(2, 0, 1)
    return out


def homography(
    height: int,
    width: int,
    factor: float = 1.0,
    angle: float = 0.0,
    shear: tuple[float, float] = (0.0, 0.0),
    aspect: float = 1.0,
    corners: np.ndarray | None = None,
) -> np.ndarray:
    """The 3x3 map of a crop zoomed by *factor*, rotated by *angle* degrees (as
    :func:`zoom`), sheared by *shear* degrees along x and y, stretched to width/height
    ratio *aspect* (area kept), all about its centre, then with its corners moved by
    *corners* (``(4, 2)`` pixels, x then y; clockwise from top-left)."""
    cx, cy = (width - 1) / 2, (height - 1) / 2
    centre = np.array([[1, 0, -cx], [0, 1, -cy], [0, 0, 1]], np.float64)
    back = np.array([[1, 0, cx], [0, 1, cy], [0, 0, 1]], np.float64)
    stretch = np.diag([np.sqrt(aspect), 1 / np.sqrt(aspect), 1.0])
    sx, sy = np.tan(np.radians(shear[0])), np.tan(np.radians(shear[1]))
    skew = np.array([[1, sx, 0], [sy, 1, 0], [0, 0, 1]], np.float64)
    turn = np.eye(3)
    turn[:2] = cv2.getRotationMatrix2D((0.0, 0.0), angle, factor)
    matrix = back @ turn @ skew @ stretch @ centre
    if corners is None or not np.any(corners):
        return matrix
    square = np.array(
        [[0, 0], [width - 1, 0], [width - 1, height - 1], [0, height - 1]], np.float32
    )
    moved = (square + corners).astype(np.float32)
    return cv2.getPerspectiveTransform(square, moved) @ matrix


def warp(block: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Every frame of a ``(T, C, H, W)`` block through the 3x3 *matrix*, edges
    repeated."""
    height, width = block.shape[2:]
    out = np.empty_like(block)
    for t in range(block.shape[0]):
        frame = np.ascontiguousarray(block[t].transpose(1, 2, 0))
        warped = cv2.warpPerspective(
            frame,
            matrix,
            (width, height),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )
        out[t] = warped.reshape(height, width, -1).transpose(2, 0, 1)
    return out


def resample(frames: np.ndarray, factor: float) -> np.ndarray:
    """Shrink every frame of a ``(T, H, W)`` stack by *factor* (area averaging) and
    bring it back to its size (bilinear): the same crop at a lower resolution."""
    if factor >= 1.0:
        return frames
    height, width = frames.shape[1:]
    small = (max(1, round(width * factor)), max(1, round(height * factor)))
    return np.stack(
        [
            cv2.resize(
                cv2.resize(np.ascontiguousarray(f), small, interpolation=cv2.INTER_AREA),
                (width, height),
                interpolation=cv2.INTER_LINEAR,
            )
            for f in frames
        ]
    )



def blur(frames: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian-blur every frame of a ``(T, H, W)`` stack, edges repeated."""
    if sigma <= 0:
        return frames
    return np.stack(
        [
            cv2.GaussianBlur(
                np.ascontiguousarray(f), (0, 0), sigma, borderType=cv2.BORDER_REPLICATE
            )
            for f in frames
        ]
    )


def apply_spatial(
    block: np.ndarray, rng: np.random.Generator, config: AugmentConfig
) -> np.ndarray:
    """Warp (zoom, rotate, shear, stretch, tilt), shift, flip, lower the resolution,
    blur, light unevenly, photometrically jitter and add noise to a ``(T, 1, H, W)``
    float block of gray frames, every draw once for the whole block except the noise (:class:`AugmentConfig`)."""
    # Each draw only when its knob is on, so a config without it draws the same
    # random sequence as before the knob existed.
    if config.scale > 0 or config.rotation > 0 or config.warps:
        factor = (
            float(rng.uniform(1.0 - config.scale, 1.0 + config.scale))
            if config.scale > 0
            else 1.0
        )
        angle = (
            float(rng.uniform(-config.rotation, config.rotation))
            if config.rotation > 0
            else 0.0
        )
        if not config.warps:
            block = zoom(block, factor, angle)
        else:
            # One homography, so the frame is interpolated once however many knobs.
            height, width = block.shape[2:]
            shear = (
                tuple(float(v) for v in rng.uniform(-config.shear, config.shear, 2))
                if config.shear > 0
                else (0.0, 0.0)
            )
            aspect = (
                float(np.exp(rng.uniform(-config.aspect, config.aspect)))
                if config.aspect > 0
                else 1.0
            )
            corners = (
                rng.uniform(-1.0, 1.0, (4, 2))
                * config.perspective
                * np.array([width, height])
                if config.perspective > 0
                else None
            )
            block = warp(
                block, homography(height, width, factor, angle, shear, aspect, corners)
            )

    if config.shift_px > 0:
        dy = int(rng.integers(-config.shift_px, config.shift_px + 1))
        dx = int(rng.integers(-config.shift_px, config.shift_px + 1))
        if dy or dx:
            # Edge padding rather than zeros: a zero border is a hard artificial edge.
            block = np.pad(
                block,
                (
                    (0, 0),
                    (0, 0),
                    (abs(dy), abs(dy)),
                    (abs(dx), abs(dx)),
                ),
                mode="edge",
            )
            h, w = block.shape[2], block.shape[3]
            y0 = abs(dy) + dy
            x0 = abs(dx) + dx
            block = block[:, :, y0 : y0 + h - 2 * abs(dy), x0 : x0 + w - 2 * abs(dx)]

    if config.flip > 0 and rng.random() < config.flip:
        block = block[:, :, :, ::-1].copy()

    if config.resample > 0:
        block[:, 0] = resample(block[:, 0], float(rng.uniform(1.0 - config.resample, 1.0)))

    if config.blur > 0:
        sigma = float(rng.uniform(0.0, config.blur))
        block[:, 0] = blur(block[:, 0], sigma)

    if config.illumination > 0:
        height, width = block.shape[2:]
        direction = float(rng.uniform(0.0, 2.0 * np.pi))
        amplitude = 255.0 * float(rng.uniform(-config.illumination, config.illumination))
        ys, xs = np.mgrid[0:height, 0:width].astype(np.float32)
        ramp = (xs / max(1, width - 1) - 0.5) * np.cos(direction) + (
            ys / max(1, height - 1) - 0.5
        ) * np.sin(direction)
        block[:] = np.clip(block + np.float32(amplitude) * ramp, 0.0, 255.0)

    if config.brightness > 0 or config.contrast > 0:
        gain = 1.0 + rng.uniform(-config.contrast, config.contrast)
        offset = 255.0 * rng.uniform(-config.brightness, config.brightness)
        block[:] = np.clip((block - 128.0) * gain + 128.0 + offset, 0.0, 255.0)

    if config.noise > 0:
        block += rng.standard_normal(block.shape, dtype=np.float32) * np.float32(
            config.noise
        )

    return block
