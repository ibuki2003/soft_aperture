"""Loading a capture session written by the Android app (see docs/capture-format.md)."""

import csv
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import rawpy
from scipy.spatial.transform import Rotation


@dataclass
class Frame:
    index: int
    path: Path
    timestamp_ns: int
    exposure_ns: int
    focus_diopter: float
    est_mm: np.ndarray  # the app's on-device estimate, device coordinates

    @property
    def mid_exposure_ns(self) -> int:
        return self.timestamp_ns + self.exposure_ns // 2


@dataclass
class Session:
    dir: Path
    meta: dict
    frames: list[Frame]  # sorted by index; frames[0] is the reference
    gyro: np.ndarray  # (n, 4): t_ns, wx, wy, wz [rad/s], device coordinates

    @classmethod
    def load(cls, d: Path) -> Session:
        meta = json.loads((d / "session.json").read_text())
        frames = [
            Frame(
                index=int(r["index"]),
                path=d / r["file"],
                timestamp_ns=int(r["sensor_timestamp_ns"]),
                exposure_ns=int(r["exposure_ns"]),
                focus_diopter=float(r["focus_distance_diopter"]),
                est_mm=np.array([float(r[k]) for k in ("est_x_mm", "est_y_mm", "est_z_mm")]),
            )
            for r in csv.DictReader((d / "frames.csv").read_text().splitlines())
        ]
        frames.sort(key=lambda f: f.index)
        gyro = []
        imu = d / "imu.csv"
        if imu.exists():
            for r in csv.DictReader(imu.read_text().splitlines()):
                if r["sensor"] == "gyro":
                    gyro.append([float(r["timestamp_ns"]), float(r["v0"]), float(r["v1"]), float(r["v2"])])
        return cls(d, meta, frames, np.array(gyro).reshape(-1, 4))

    @property
    def binning(self) -> int:
        """Sensor pixels per stored pixel along each axis (RAW_BINNED stores 2x2 sums)."""
        return 2 if self.meta.get("format") == "RAW_BINNED" else 1

    @property
    def capture_size(self) -> tuple[int, int]:
        """Size of the stored images (sensor orientation)."""
        w, h = self.meta["capture_size"]
        return w // self.binning, h // self.binning

    def intrinsics(self, scale: float) -> np.ndarray:
        """K in pixels of the stored (sensor-oriented) image downscaled by `scale`."""
        cal = self.meta.get("lens_intrinsic_calibration")
        if cal and cal[0] > 0:
            fx, fy, cx, cy, s = cal
            l, t = self.meta.get("active_array", [0, 0])[:2]
            cx, cy = cx - l, cy - t
        else:  # fall back to focal length / sensor size
            w, h = self.meta["capture_size"]
            sw, _ = self.meta["sensor_physical_size_mm"]
            fx = fy = self.meta["focal_lengths_mm"][0] / sw * w
            cx, cy, s = w / 2, h / 2, 0.0
        # Sensor pixels -> stored pixels. A binned pixel's centroid is 2x+1 / 2x for even / odd x
        # (docs/capture-format.md), i.e. 2x + 0.5 on average: x_stored = (x - (b-1)/2) / b.
        b = self.binning
        fx, fy, s = fx / b, fy / b, s / b
        cx, cy = (cx - (b - 1) / 2) / b, (cy - (b - 1) / 2) / b
        return np.array([[fx * scale, s * scale, cx * scale], [0, fy * scale, cy * scale], [0, 0, 1]])

    @property
    def distortion(self) -> np.ndarray:
        """Camera2 LENS_DISTORTION [k1, k2, k3, p1, p2] (zeros if absent)."""
        return np.array(self.meta.get("lens_distortion", [0.0] * 5), dtype=np.float64)

    def undistort_px(self, px: np.ndarray, K: np.ndarray) -> np.ndarray:
        return _to_px(undistort(_to_norm(px, K), self.distortion), K)

    def distort_px(self, px: np.ndarray, K: np.ndarray) -> np.ndarray:
        return _to_px(distort(_to_norm(px, K), self.distortion), K)

    def focus_point_px(self, scale: float) -> np.ndarray:
        """AF point in pixels of the sensor-oriented image (center if not tapped)."""
        u, v = self.meta.get("focus", {}).get("point_normalized", [0.5, 0.5])
        w, h = self.capture_size
        return np.array([u * w * scale, v * h * scale])

    def device_to_camera(self) -> np.ndarray:
        """Rotation from device coordinates to camera coordinates (rear camera)."""
        th = np.radians(self.meta.get("sensor_orientation", 0))
        c, s = np.cos(th), np.sin(th)
        return np.diag([1.0, -1.0, -1.0]) @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])

    def gyro_rotation(self, t0_ns: int, t1_ns: int) -> np.ndarray | None:
        """Camera rotation R with X_cam(t1) = R X_cam(t0), from integrating the gyro."""
        g = self.gyro
        if len(g) < 2 or t0_ns < g[0, 0] or t1_ns > g[-1, 0]:
            return None
        lo, hi = sorted((t0_ns, t1_ns))
        ts = np.concatenate([[lo], g[(g[:, 0] > lo) & (g[:, 0] < hi), 0], [hi]])
        w = np.stack([np.interp(ts, g[:, 0], g[:, k]) for k in (1, 2, 3)], axis=1)
        dev = Rotation.identity()
        for k in range(1, len(ts)):  # device attitude at hi relative to lo
            dev = dev * Rotation.from_rotvec(0.5 * (w[k] + w[k - 1]) * (ts[k] - ts[k - 1]) * 1e-9)
        Q = self.device_to_camera()
        R = Q @ dev.as_matrix().T @ Q.T
        return R if t1_ns >= t0_ns else R.T

    @property
    def physical_aperture_mm(self) -> float:
        return float(self.meta["physical_aperture_mm"])


def distort(xn: np.ndarray, k: np.ndarray) -> np.ndarray:
    """Ideal normalized coordinates -> distorted (Brown model, same form as OpenCV)."""
    x, y = xn[..., 0], xn[..., 1]
    r2 = x * x + y * y
    rad = 1 + k[0] * r2 + k[1] * r2**2 + k[2] * r2**3
    xd = x * rad + 2 * k[3] * x * y + k[4] * (r2 + 2 * x * x)
    yd = y * rad + k[3] * (r2 + 2 * y * y) + 2 * k[4] * x * y
    return np.stack([xd, yd], axis=-1)


def undistort(xd: np.ndarray, k: np.ndarray, iters: int = 20) -> np.ndarray:
    x = xd.copy()
    for _ in range(iters):
        x = x + (xd - distort(x, k))
    return x


def _to_norm(px, K):
    return (px - K[:2, 2]) / np.diag(K)[:2]


def _to_px(xn, K):
    return xn * np.diag(K)[:2] + K[:2, 2]


def develop(path: Path, half: bool = True) -> np.ndarray:
    """Linear camera-WB sRGB float32 image in sensor orientation, roughly in [0, 1]."""
    if path.suffix.lower() != ".dng":
        import cv2

        img = cv2.imread(str(path), cv2.IMREAD_COLOR_RGB | cv2.IMREAD_IGNORE_ORIENTATION).astype(np.float32) / 255
        return srgb_to_linear(img)
    with rawpy.imread(str(path)) as raw:
        rgb = raw.postprocess(
            half_size=half,
            user_flip=0,
            use_camera_wb=True,
            no_auto_bright=True,
            gamma=(1, 1),
            output_bps=16,
        )
    return rgb.astype(np.float32) / 65535


def srgb_to_linear(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * x ** (1 / 2.4) - 0.055)
