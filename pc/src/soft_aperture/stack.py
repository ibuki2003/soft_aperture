"""Naive synthesis without pose estimation: align every frame to the reference with a
similarity transform fitted to SIFT matches in the AF area, then average them equally.

Useful as a baseline and as a fallback when `align` fails. The focus plane is wherever the
AF area is; the aperture is simply everything that was captured (no D, no weights) and lens
distortion is not corrected."""

import cv2
import numpy as np

from .align import to_gray8
from .render import auto_gain, to_output
from .session import Session, develop


def run(args) -> None:
    session = Session.load(args.session)
    half = not args.full
    imgs = [develop(f.path, half=half) for f in session.frames]
    h, w = imgs[0].shape[:2]
    scale = w / session.capture_size[0]
    fp = session.focus_point_px(scale)
    radius = args.focus_radius * w

    sift = cv2.SIFT_create(nfeatures=args.features)
    kp0, des0 = sift.detectAndCompute(to_gray8(imgs[0]), None)
    p0 = np.array([k.pt for k in kp0], np.float32)
    near = np.linalg.norm(p0 - fp, axis=1) < radius
    p0, des0 = p0[near], des0[near]
    print(f"reference: {len(p0)} features in the AF area")
    bf = cv2.BFMatcher(cv2.NORM_L2)

    acc = np.zeros_like(imgs[0])
    norm = np.zeros((h, w, 1), np.float32)
    used = 0
    for f, img in zip(session.frames, imgs):
        kp, des = sift.detectAndCompute(to_gray8(img), None)
        good = [m for m, m2 in bf.knnMatch(des0, des, k=2) if m.distance < 0.75 * m2.distance]
        src = np.array([kp[m.trainIdx].pt for m in good], np.float32).reshape(-1, 2)
        dst = p0[[m.queryIdx for m in good]]
        M, inl = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=args.ransac) if len(good) >= 3 else (None, None)
        n_inl = int(inl.sum()) if inl is not None else 0
        if M is None or n_inl < args.min_inliers:
            print(f"  frame {f.index}: {n_inl} inliers, skipped")
            continue
        r = np.linalg.norm(src @ M[:, :2].T + M[:, 2] - dst, axis=1)[inl.ravel() > 0]
        print(f"  frame {f.index}: {n_inl} inliers, median residual {np.median(r):.2f} px")
        acc += cv2.warpAffine(img, M, (w, h))
        norm += cv2.warpAffine(np.ones((h, w), np.float32), M, (w, h))[..., None]
        used += 1
    out_img = acc / np.maximum(norm, 1e-6)

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / "stack.png"
    gain = auto_gain(imgs[0]) * 2**args.ev
    cv2.imwrite(str(path), to_output(out_img, gain, session.meta.get("sensor_orientation", 0)))
    print(f"averaged {used} of {len(imgs)} frames; wrote {path}")
