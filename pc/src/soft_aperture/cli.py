import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .align import Alignment, align, select_focus
from .render import auto_gain, synthesize, to_output, warp_to_reference
from .report import alignment_figure, pupil_figure
from .session import Session, develop
from .weights import PupilFit, fit_pupil


def pair(s: str) -> np.ndarray:
    return np.array([float(v) for v in s.split(",")])


def cmd_align(args) -> None:
    session = Session.load(args.session)
    al, stats = align(
        session,
        full=args.full,
        max_blur_px=args.max_blur,
        focus_radius=args.focus_radius,
        focus_distance_mm=args.focus_distance,
        gyro_sigma=np.radians(args.gyro_sigma),
    )
    args.out.mkdir(parents=True, exist_ok=True)
    al.save(args.out / "alignment.npz")
    alignment_figure(session, al, stats, args.out / "alignment.png")
    c = al.centers_mm()
    print(f"camera centers span {np.ptp(c[:, 0]):.1f} x {np.ptp(c[:, 1]):.1f} mm (x, y), z {np.ptp(c[:, 2]):.1f} mm")
    print(f"wrote {args.out / 'alignment.npz'}, {args.out / 'alignment.png'}")


def cmd_render(args) -> None:
    session = Session.load(args.session)
    al = Alignment.load(args.out / "alignment.npz")
    a = args.view_aperture or session.physical_aperture_mm
    D = args.diameter or session.meta["settings"]["required_aperture_mm"]

    rho = al.rho_focus
    if args.focus_depth:
        rho = 1 / args.focus_depth
    elif args.focus_point is not None:
        w, h = session.capture_size
        p = session.undistort_px(args.focus_point * [w * al.scale, h * al.scale], al.K)
        rho = float(np.median(al.tracks.rho[select_focus(al.tracks, p, al.focus_radius_px)]))
    print(f"focus plane at {1 / rho:.0f} mm")

    fit = fit_pupil(al.centers_mm()[:, :2], a, D, center=args.center, apodize=args.apodize, smooth=args.pupil_smooth)
    print(f"target D={D} mm, view a={a:.2f} mm: N_eff {fit.n_eff:.1f} of {len(al.frames)}, pupil rms error {fit.rms_error:.1%}")

    export(session, al, fit, rho, a, D, args.apodize, args.ev, args.out, args.tag or f"D{D:g}", args.save_linear)


def cmd_gui(args) -> None:
    from .gui import run  # pulls in the interactive matplotlib backend

    run(args)


def cmd_stack(args) -> None:
    from .stack import run

    run(args)


def cmd_animate(args) -> None:
    from .animate import run

    run(args)


def export(session: Session, al: Alignment, fit: PupilFit, rho: float, a: float, D: float, apodize: float, ev: float, out: Path, tag: str, save_linear: bool = False) -> None:
    """Full-resolution synthesis with the given pupil fit; writes synth_<tag>.png/.json, pupil_<tag>.png, reference.png."""
    out.mkdir(parents=True, exist_ok=True)
    pupil_figure(al, fit, a, D, out / f"pupil_{tag}.png")

    img = synthesize(session, al, fit.weights, rho)
    ref, _ = warp_to_reference(develop(session.frames[al.frames[0]].path, half=al.scale < 1), session, al.K, np.eye(3))
    gain = auto_gain(ref) * 2**ev
    orient = session.meta.get("sensor_orientation", 0)
    cv2.imwrite(str(out / f"synth_{tag}.png"), to_output(img, gain, orient))
    cv2.imwrite(str(out / "reference.png"), to_output(ref, gain, orient))
    if save_linear:
        np.save(out / f"synth_{tag}.npy", img)
    (out / f"synth_{tag}.json").write_text(
        json.dumps(
            {
                "diameter_mm": D,
                "view_aperture_mm": a,
                "apodize": apodize,
                "pupil_smooth_mm": fit.smooth,
                "focus_depth_mm": 1 / rho,
                "center_mm": fit.center.tolist(),
                "n_eff": fit.n_eff,
                "pupil_rms_error": fit.rms_error,
                "weights": dict(zip(map(str, al.frames), fit.weights.round(5).tolist())),
            },
            indent=2,
        )
    )
    print(f"wrote {out}/synth_{tag}.png, pupil_{tag}.png, reference.png")


def main() -> None:
    p = argparse.ArgumentParser(prog="soft-aperture", description="Synthetic-aperture compositing of a capture session.")
    sub = p.add_subparsers(required=True)

    def common(sp):
        sp.add_argument("session", type=Path, help="session directory (contains session.json)")
        sp.add_argument("-o", "--out", type=Path, help="output directory (default: <session>/soft_aperture)")

    a = sub.add_parser("align", help="estimate camera poses and the focus plane")
    common(a)
    a.add_argument("--full", action="store_true", help="analyze at full resolution (default: half)")
    a.add_argument("--max-blur", type=float, default=np.inf, help="skip frames whose gyro motion blur exceeds this [px, full res]")
    a.add_argument("--focus-radius", type=float, default=0.08, help="AF area radius as a fraction of the image width")
    a.add_argument("--focus-distance", type=float, help="override the AF distance [mm] (sets the absolute scale)")
    a.add_argument("--gyro-sigma", type=float, default=0.05, help="trust in gyro rotation between consecutive frames [deg]; 0 disables")
    a.set_defaults(func=cmd_align)

    r = sub.add_parser("render", help="synthesize the image from an alignment")
    common(r)
    r.add_argument("-D", "--diameter", type=float, help="target aperture diameter [mm] (default: session setting)")
    r.add_argument("--view-aperture", type=float, help="per-view physical aperture [mm] (default: session value)")
    r.add_argument("--apodize", type=float, default=0.0, help="taper the target pupil over this outer fraction of the radius")
    r.add_argument("--pupil-smooth", type=float, help="low-pass sigma [mm] when matching the pupil (default: a/3)")
    r.add_argument("--center", type=pair, help="target pupil center x,y [mm] (default: mean of camera centers)")
    g = r.add_mutually_exclusive_group()
    g.add_argument("--focus-depth", type=float, help="focus plane depth [mm]")
    g.add_argument("--focus-point", type=pair, help="refocus on features near u,v (normalized, sensor orientation)")
    r.add_argument("--ev", type=float, default=0.0, help="exposure adjustment on top of auto gain [EV]")
    r.add_argument("--tag", help="output file name tag (default: D<diameter>)")
    r.add_argument("--save-linear", action="store_true", help="also save the linear float image as .npy")
    r.set_defaults(func=cmd_render)

    v = sub.add_parser("gui", help="interactive preview: aperture, focus and exposure; exports like render")
    common(v)
    v.add_argument("--view-aperture", type=float, help="per-view physical aperture [mm] (default: session value)")
    v.add_argument("--preview-width", type=int, default=900, help="preview image width [px, sensor orientation]")
    v.set_defaults(func=cmd_gui)

    k = sub.add_parser("stack", help="naive baseline: similarity-align on the AF area and average all frames (no align needed)")
    common(k)
    k.add_argument("--full", action="store_true", help="full resolution (default: half)")
    k.add_argument("--focus-radius", type=float, default=0.08, help="AF area radius as a fraction of the image width")
    k.add_argument("--features", type=int, default=4000, help="SIFT features per frame")
    k.add_argument("--ransac", type=float, default=2.0, help="RANSAC threshold [px]")
    k.add_argument("--min-inliers", type=int, default=6, help="skip frames with fewer matches in the AF area")
    k.add_argument("--ev", type=float, default=0.0, help="exposure adjustment on top of auto gain [EV]")
    k.set_defaults(func=cmd_stack)

    m = sub.add_parser("animate", help="write anim_D.mp4 and anim_focus.mp4 sweeping D and focus around the defaults")
    common(m)
    m.add_argument("-D", "--diameter", type=float, help="D for the focus sweep [mm] (default: session setting)")
    m.add_argument("--view-aperture", type=float, help="per-view physical aperture [mm] (default: session value)")
    m.add_argument("--apodize", type=float, default=0.0, help="taper the target pupil over this outer fraction of the radius")
    m.add_argument("--d-range", type=pair, help="D sweep min,max [mm] (default: a .. extent of the camera centers)")
    m.add_argument("--focus-range", type=pair, help="focus sweep near,far [mm] (default: 1st..99th percentile of feature depths)")
    m.add_argument("--frames", type=int, default=40, help="frames per sweep direction")
    m.add_argument("--fps", type=float, default=20)
    m.add_argument("--crf", type=int, default=14, help="x264 quality (lower = better; needs ffmpeg on PATH)")
    m.add_argument("--no-bounce", dest="bounce", action="store_false", help="sweep one way only (default: there and back, loops seamlessly)")
    m.add_argument("--width", type=int, default=900, help="width [px, sensor orientation]; shares the gui preview cache")
    m.add_argument("--ev", type=float, default=0.0, help="exposure adjustment on top of auto gain [EV]")
    m.set_defaults(func=cmd_animate)

    args = p.parse_args()
    args.out = args.out or args.session / "soft_aperture"
    args.func(args)
