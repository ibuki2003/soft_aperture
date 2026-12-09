"""Sweep animations around the default settings: one varies D, the other the focus depth.

Default settings: the session's target D, the AF focus plane, the target pupil centered on
the mean camera position, no apodization. Frames use the low-resolution `Preview`."""

import subprocess

import cv2
import numpy as np

from .align import Alignment
from .preview import Preview, parameter_ranges
from .session import Session
from .weights import fit_pupil


def write_video(path, frames, fps: float, crf: int) -> None:
    """H.264 through the ffmpeg CLI (OpenCV's writer has no quality control)."""
    h, w = frames[0].shape[:2]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", str(fps), "-i", "-"]
    cmd += ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"]  # yuv420p needs even sizes
    cmd += ["-c:v", "libx264", "-crf", str(crf), "-preset", "slow", "-pix_fmt", "yuv420p", str(path)]
    subprocess.run(cmd, input=b"".join(f.tobytes() for f in frames), check=True)


def label(rgb: np.ndarray, text: str) -> np.ndarray:
    """8-bit BGR with white, black-outlined text in the top-left corner.

    The outline is the same stroke drawn at offsets: a thicker stroke would also widen the
    glyph advance and drift away from the white text."""
    img = np.ascontiguousarray((rgb[..., ::-1] * 255).round().astype(np.uint8))
    scale = img.shape[1] / 900
    x, y = int(12 * scale), int(36 * scale)
    t = max(1, round(1.5 * scale))
    o = max(1, round(2 * scale))
    for dx in (-o, 0, o):
        for dy in (-o, 0, o):
            if dx or dy:
                cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), t, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), t, cv2.LINE_AA)
    return img


def run(args) -> None:
    session = Session.load(args.session)
    al = Alignment.load(args.out / "alignment.npz")
    a = args.view_aperture or session.physical_aperture_mm
    D0 = args.diameter or session.meta["settings"]["required_aperture_mm"]
    rho0 = al.rho_focus
    centers = al.centers_mm()[:, :2]
    pv = Preview(session, al, args.width, args.out / "preview_cache.npz")
    d_range, focus_range = parameter_ranges(al, a, D0)
    d_range = args.d_range if args.d_range is not None else d_range
    focus_range = args.focus_range if args.focus_range is not None else focus_range

    def fit(D):
        return fit_pupil(centers, a, D, apodize=args.apodize)

    def there_and_back(x):
        return np.r_[x, x[-2:0:-1]] if args.bounce else x

    # D sweep at the default focus
    frames = []
    for D in there_and_back(np.linspace(*d_range, args.frames)):
        f = fit(D)
        frames.append(label(pv.to_display(pv.synthesize(f.weights, rho0), args.ev), f"D {D:.1f} mm  N_eff {f.n_eff:.1f}"))
        print(f"  D {D:.2f} mm")
    write_video(args.out / "anim_D.mp4", frames, args.fps, args.crf)

    # focus sweep at the default D, uniform in inverse depth (= uniform in defocus blur)
    w0 = fit(D0).weights
    frames = []
    for rho in there_and_back(np.linspace(1 / focus_range[0], 1 / focus_range[1], args.frames)):
        frames.append(label(pv.to_display(pv.synthesize(w0, rho), args.ev), f"focus {1 / rho:.0f} mm  D {D0:g} mm"))
        print(f"  focus {1 / rho:.0f} mm")
    write_video(args.out / "anim_focus.mp4", frames, args.fps, args.crf)
    print(f"wrote {args.out / 'anim_D.mp4'}, {args.out / 'anim_focus.mp4'}")
