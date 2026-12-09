"""Warp every view onto the reference through the focus plane and sum with weights.

The output has the geometry of the reference view with lens distortion removed."""

import cv2
import numpy as np

from .align import Alignment
from .session import Session, develop, linear_to_srgb


def warp_to_reference(img: np.ndarray, session: Session, K: np.ndarray, H: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample `img` (a distorted capture) at H @ p for every ideal reference pixel p.
    Returns the warped image and its coverage mask."""
    h, w = img.shape[:2]
    p = np.stack(np.meshgrid(np.arange(w, dtype=np.float64), np.arange(h, dtype=np.float64)), axis=-1)
    q = p @ H[:, :2].T + H[:, 2]
    src = session.distort_px(q[..., :2] / q[..., 2:], K).astype(np.float32)
    out = cv2.remap(img, src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    mask = cv2.remap(np.ones((h, w), np.float32), src[..., 0], src[..., 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT)
    return out, mask


def synthesize(session: Session, al: Alignment, weights: np.ndarray, rho_focus: float, min_weight: float = 1e-3, log=print) -> np.ndarray:
    """Linear RGB image in the reference (sensor-oriented, undistorted) frame."""
    acc = norm = None
    for i, (n, w) in enumerate(zip(al.frames, weights)):
        if w < min_weight * weights.max():
            continue
        img, mask = warp_to_reference(develop(session.frames[n].path, half=al.scale < 1), session, al.K, al.plane_homography(i, rho_focus))
        if acc is None:
            acc = np.zeros_like(img)
            norm = np.zeros(img.shape[:2] + (1,), np.float32)
        acc += w * img
        norm += w * mask[..., None]
        log(f"  frame {n}: weight {w:.3f}")
    return acc / np.maximum(norm, 1e-6)


def to_output(linear: np.ndarray, gain: float, sensor_orientation: int) -> np.ndarray:
    """16-bit BGR sRGB, rotated to the display orientation."""
    out = (linear_to_srgb(linear * gain) * 65535).astype(np.uint16)[..., ::-1]
    rot = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}.get(sensor_orientation)
    return cv2.rotate(out, rot) if rot is not None else out


def auto_gain(linear: np.ndarray) -> float:
    return 0.9 / max(np.percentile(linear.mean(axis=2), 99), 1e-6)
