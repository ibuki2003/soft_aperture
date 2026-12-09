"""Per-view weights so that the synthesized aperture approximates a target pupil.

Each view contributes its own pupil (a disc of the physical aperture diameter `a`) at its
camera center. The defocus kernel of the sum is the weighted sum of those discs, scaled by
the defocus amount, so matching it to the target pupil once is valid for every depth.
Vignetting (cat's-eye pupils) is ignored: the per-view pupil is a uniform disc.

The pupils are compared after a Gaussian low-pass of width `smooth`. With views about
one aperture apart, the gaps between their discs are unavoidable; they only matter for
point-like or thin bright detail, while the low-frequency part decides how extended
out-of-focus areas look. Fitting and reporting the unsmoothed error would chase gaps
that no weighting can fill.
"""

from dataclasses import dataclass

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import nnls


@dataclass
class PupilFit:
    weights: np.ndarray  # (N,) normalized to sum 1
    center: np.ndarray  # target center [mm]
    grid_x: np.ndarray
    grid_y: np.ndarray
    synthesized: np.ndarray  # pupil from the weighted views, same scale as `target`
    target: np.ndarray
    synthesized_lp: np.ndarray  # both after the low-pass used for fitting
    target_lp: np.ndarray
    smooth: float  # low-pass sigma [mm]

    @property
    def n_eff(self) -> float:
        w = self.weights
        return float(w.sum() ** 2 / (w**2).sum())

    @property
    def rms_error(self) -> float:
        """Low-passed RMS deviation inside the target, relative to the low-passed target's peak."""
        inside = self.target > 0
        d = (self.synthesized_lp - self.target_lp)[inside]
        return float(np.sqrt(np.mean(d**2)) / self.target_lp.max())


def disc(r: np.ndarray, radius: float, h: float) -> np.ndarray:
    """Anti-aliased disc profile over the grid spacing h."""
    return np.clip((radius - r) / h + 0.5, 0, 1)


def target_profile(r: np.ndarray, diameter: float, apodize: float, h: float) -> np.ndarray:
    """Uniform disc, or with a raised-cosine taper over the outer `apodize` fraction of the radius."""
    R = diameter / 2
    if apodize <= 0:
        return disc(r, R, h)
    r0 = R * (1 - apodize)
    x = np.clip((r - r0) / (R - r0), 0, 1)
    return 0.5 * (1 + np.cos(np.pi * x))


def fit_pupil(
    centers_xy: np.ndarray,
    view_diameter: float,
    target_diameter: float,
    center: np.ndarray | None = None,
    apodize: float = 0.0,
    smooth: float | None = None,
    samples_per_view: int = 12,
) -> PupilFit:
    """`smooth`: low-pass sigma [mm] for the comparison (default: a third of the view aperture)."""
    if center is None:
        center = centers_xy.mean(axis=0)
    smooth = view_diameter / 3 if smooth is None else smooth
    h = view_diameter / samples_per_view
    pad = h + 3 * smooth  # room for the low-pass tails
    lo = np.minimum(centers_xy.min(0) - view_diameter / 2, center - target_diameter / 2) - pad
    hi = np.maximum(centers_xy.max(0) + view_diameter / 2, center + target_diameter / 2) + pad
    gx = np.arange(lo[0], hi[0], h)
    gy = np.arange(lo[1], hi[1], h)
    X, Y = np.meshgrid(gx, gy)
    pts = np.c_[X.ravel(), Y.ravel()]

    A = np.stack([disc(np.linalg.norm(pts - c, axis=1), view_diameter / 2, h) for c in centers_xy], axis=1)
    b = target_profile(np.linalg.norm(pts - center, axis=1), target_diameter, apodize, h)

    def lowpass(v):
        return gaussian_filter(v.reshape(X.shape), smooth / h, mode="constant").ravel() if smooth > 0 else v

    A_lp = np.stack([lowpass(a) for a in A.T], axis=1)
    b_lp = lowpass(b)
    w, _ = nnls(A_lp, b_lp, maxiter=50 * A.shape[1])
    if w.sum() == 0:
        raise RuntimeError("no view lies inside the target aperture")
    shape = X.shape
    return PupilFit(
        w / w.sum(), center, gx, gy, (A @ w).reshape(shape), b.reshape(shape), (A_lp @ w).reshape(shape), b_lp.reshape(shape), smooth
    )
