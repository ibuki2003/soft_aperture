"""Sweep animations around the default settings: one varies D, the other the focus depth.

Default settings: the session's target D, the AF focus plane, the target pupil centered on
the mean camera position, no apodization. Frames use the low-resolution `Preview`."""

import cv2
import numpy as np

from .align import Alignment
from .preview import Preview, parameter_ranges
from .session import Session
from .weights import fit_pupil


def write_video(path, frames, fps: float) -> None:
    h, w = frames[0].shape[:2]
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    if not vw.isOpened():
        raise RuntimeError(f"cannot open video writer for {path}")
    for f in frames:
        vw.write(f)
    vw.release()


def label(rgb: np.ndarray, text: str) -> np.ndarray:
    """8-bit BGR with the text in the top-left corner."""
    img = np.ascontiguousarray((rgb[..., ::-1] * 255).round().astype(np.uint8))
    scale = img.shape[1] / 900
    org = (int(12 * scale), int(36 * scale))
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), max(1, int(4 * scale)), cv2.LINE_AA)
    cv2.putText(img, text, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), max(1, int(1.5 * scale)), cv2.LINE_AA)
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
    write_video(args.out / "anim_D.mp4", frames, args.fps)

    # focus sweep at the default D, uniform in inverse depth (= uniform in defocus blur)
    w0 = fit(D0).weights
    frames = []
    for rho in there_and_back(np.linspace(1 / focus_range[0], 1 / focus_range[1], args.frames)):
        frames.append(label(pv.to_display(pv.synthesize(w0, rho), args.ev), f"focus {1 / rho:.0f} mm  D {D0:g} mm"))
        print(f"  focus {1 / rho:.0f} mm")
    write_video(args.out / "anim_focus.mp4", frames, args.fps)
    print(f"wrote {args.out / 'anim_D.mp4'}, {args.out / 'anim_focus.mp4'}")
