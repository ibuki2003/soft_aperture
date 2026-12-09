"""Fast low-resolution synthesis for interactive use and animations.

Every frame is developed and undistorted once into a cache (`preview_cache.npz` next to the
alignment), so changing the weights or the focus plane only re-warps small images."""

from pathlib import Path

import cv2
import numpy as np

from .align import Alignment
from .render import auto_gain, warp_to_reference
from .session import Session, develop, linear_to_srgb


def load_previews(session: Session, al: Alignment, width: int, cache: Path) -> tuple[np.ndarray, float]:
    """Undistorted reference-geometry previews (N, h, w, 3) float16, and their scale relative to the analysis image."""
    s = width / (2 * al.K[0, 2])
    if cache.exists():
        z = np.load(cache)
        if z["frames"].tolist() == al.frames and z["imgs"].shape[2] == width:
            return z["imgs"], float(z["s"])
    imgs = []
    for n in al.frames:
        print(f"  developing frame {n} for preview")
        img, _ = warp_to_reference(develop(session.frames[n].path, half=al.scale < 1), session, al.K, np.eye(3))
        imgs.append(cv2.resize(img, (width, round(img.shape[0] * width / img.shape[1])), interpolation=cv2.INTER_AREA).astype(np.float16))
    imgs = np.stack(imgs)
    np.savez(cache, imgs=imgs, s=s, frames=np.array(al.frames))
    return imgs, s


class Preview:
    def __init__(self, session: Session, al: Alignment, width: int, cache: Path):
        self.al = al
        self.orient = session.meta.get("sensor_orientation", 0)
        imgs, self.s = load_previews(session, al, width, cache)
        self.S = np.diag([self.s, self.s, 1.0])
        self.gain = auto_gain(imgs[0].astype(np.float32))
        # uint16 in memory: half the size of float32 and warps faster
        self.img_max = float(imgs.max())
        self.imgs = (np.clip(imgs.astype(np.float32) / self.img_max, 0, 1) * 65535).astype(np.uint16)
        self.ones = np.ones(self.imgs.shape[1:3], np.float32)

    def synthesize(self, weights: np.ndarray, rho: float) -> np.ndarray:
        """Linear RGB in the reference frame (sensor orientation), same as render.synthesize at low resolution."""
        h, w = self.imgs.shape[1:3]
        acc = np.zeros((h, w, 3), np.float32)
        norm = np.zeros((h, w), np.float32)
        Sinv = np.linalg.inv(self.S)
        flags = cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP
        for i, wi in enumerate(weights):
            if wi < 1e-3 * weights.max():
                continue
            H = self.S @ self.al.plane_homography(i, rho) @ Sinv
            acc += wi * cv2.warpPerspective(self.imgs[i], H, (w, h), flags=flags, borderValue=0)
            norm += wi * cv2.warpPerspective(self.ones, H, (w, h), flags=flags, borderValue=0)
        return acc / (np.maximum(norm, 1e-6)[..., None] * 65535 / self.img_max)

    def to_display(self, linear: np.ndarray, ev: float = 0.0) -> np.ndarray:
        """sRGB float in [0, 1], rotated to the display orientation."""
        rgb = linear_to_srgb(np.clip(linear * (self.gain * 2**ev), 0, 1))
        return np.rot90(rgb, k={90: -1, 180: 2, 270: 1}.get(self.orient, 0))

    def display_to_sensor(self, x, y) -> np.ndarray:
        h, w = self.imgs.shape[1:3]
        return {
            90: np.array([y, h - 1 - x]),
            180: np.array([w - 1 - x, h - 1 - y]),
            270: np.array([w - 1 - y, x]),
        }.get(self.orient, np.array([x, y]))


def parameter_ranges(al: Alignment, view_diameter: float, D: float) -> tuple[tuple[float, float], tuple[float, float]]:
    """Useful (D_min, D_max) [mm] and (near, far) focus depths [mm] for sliders and sweeps."""
    c = al.centers_mm()[:, :2]
    d_max = 2 * np.max(np.linalg.norm(c - c.mean(axis=0), axis=1)) + view_diameter
    rho = al.tracks.rho
    return (view_diameter, max(d_max, D)), (1 / np.percentile(rho, 99), 1 / np.percentile(rho, 1))
