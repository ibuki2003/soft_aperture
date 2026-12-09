"""Pose estimation by matching every frame against the reference (first) frame.

Model: the reference camera is at the origin. A feature j seen at pixel p_j in the
reference lies at X_j = K^-1 p_j / rho_j (rho_j: inverse depth [1/mm]). Frame i sees
it at K (R_i X_j + t_i), i.e. up to scale K (R_i K^-1 p_j + rho_j t_i).
R_i, t_i, rho_j are fitted jointly (small bundle adjustment). Only t*rho is observable;
the scale is fixed afterwards so that the in-focus features near the AF point lie at the
AF distance reported by the camera.
"""

from dataclasses import dataclass

import cv2
import numpy as np
from scipy.spatial.transform import Rotation

from .session import Session, develop, linear_to_srgb


@dataclass
class Tracks:
    ref_px: np.ndarray  # (M, 2) feature position in the reference image (undistorted)
    sharpness: np.ndarray  # (M,) local contrast in the reference image
    rho: np.ndarray  # (M,) inverse depth [1/mm]
    frame: np.ndarray  # (K,) observation -> frame number (position in Alignment.frames)
    track: np.ndarray  # (K,) observation -> track
    obs_px: np.ndarray  # (K, 2)
    residual_px: np.ndarray  # (K,)


@dataclass
class Alignment:
    K: np.ndarray  # intrinsics of the analysis image
    scale: float  # analysis image size / capture size
    frames: list[int]  # frame indices that were aligned (frames[0] = reference)
    rotvec: np.ndarray  # (N, 3) R_i: reference camera -> frame i camera
    t_mm: np.ndarray  # (N, 3)
    tracks: Tracks
    rho_focus: float  # inverse depth of the focus plane [1/mm]
    focus_px: np.ndarray
    focus_radius_px: float
    focus_tracks: np.ndarray  # track ids judged to be in focus at the AF point
    scale_from_af: bool  # False when the absolute scale is unknown (AF at infinity)

    def rotation(self, i: int) -> np.ndarray:
        return Rotation.from_rotvec(self.rotvec[i]).as_matrix()

    def centers_mm(self) -> np.ndarray:
        """Camera centers in reference camera coordinates (x right, y down, z forward)."""
        R = Rotation.from_rotvec(self.rotvec).as_matrix()
        return -np.einsum("nji,nj->ni", R, self.t_mm)

    def plane_homography(self, i: int, rho: float) -> np.ndarray:
        """Maps reference pixels on the fronto-parallel plane 1/rho to frame i pixels."""
        e3 = np.array([0.0, 0.0, 1.0])
        M = self.rotation(i) + rho * np.outer(self.t_mm[i], e3)
        return self.K @ M @ np.linalg.inv(self.K)

    def save(self, path) -> None:
        tr = self.tracks
        np.savez(
            path,
            K=self.K,
            scale=self.scale,
            frames=self.frames,
            rotvec=self.rotvec,
            t_mm=self.t_mm,
            rho_focus=self.rho_focus,
            focus_px=self.focus_px,
            focus_radius_px=self.focus_radius_px,
            focus_tracks=self.focus_tracks,
            scale_from_af=self.scale_from_af,
            ref_px=tr.ref_px,
            sharpness=tr.sharpness,
            rho=tr.rho,
            obs_frame=tr.frame,
            obs_track=tr.track,
            obs_px=tr.obs_px,
            residual_px=tr.residual_px,
        )

    @classmethod
    def load(cls, path) -> Alignment:
        z = np.load(path)
        tracks = Tracks(z["ref_px"], z["sharpness"], z["rho"], z["obs_frame"], z["obs_track"], z["obs_px"], z["residual_px"])
        return cls(
            K=z["K"],
            scale=float(z["scale"]),
            frames=z["frames"].tolist(),
            rotvec=z["rotvec"],
            t_mm=z["t_mm"],
            tracks=tracks,
            rho_focus=float(z["rho_focus"]),
            focus_px=z["focus_px"],
            focus_radius_px=float(z["focus_radius_px"]),
            focus_tracks=z["focus_tracks"],
            scale_from_af=bool(z["scale_from_af"]),
        )


def to_gray8(rgb: np.ndarray) -> np.ndarray:
    y = rgb @ np.array([0.2126, 0.7152, 0.0722], dtype=np.float32)
    y = y / max(np.percentile(y, 99.5), 1e-6)
    return (linear_to_srgb(y) * 255).astype(np.uint8)


def match_to_reference(gray: list[np.ndarray], n_features: int, log=print):
    """SIFT match of each frame against gray[0]. Returns ref keypoints and per-frame matches."""
    sift = cv2.SIFT_create(nfeatures=n_features)
    feats = [sift.detectAndCompute(g, None) for g in gray]
    kp0, des0 = feats[0]
    ref_px = np.array([k.pt for k in kp0], dtype=np.float64)
    bf = cv2.BFMatcher(cv2.NORM_L2)
    thr = 0.03 * gray[0].shape[1]  # loose: only removes gross mismatches, parallax must survive
    matches = []
    for n, (kp, des) in enumerate(feats[1:], start=1):
        good = [m for m, m2 in bf.knnMatch(des0, des, k=2) if m.distance < 0.75 * m2.distance]
        q = np.array([m.queryIdx for m in good])
        p = np.array([kp[m.trainIdx].pt for m in good])
        if len(good) >= 8:
            _, inl = cv2.findHomography(ref_px[q], p, cv2.RANSAC, thr)
            keep = inl.ravel().astype(bool)
            q, p = q[keep], p[keep]
        log(f"  frame {n}: {len(q)} matches")
        matches.append((q, p))
    return ref_px, matches


def local_sharpness(gray: np.ndarray, pts: np.ndarray, r: int = 4) -> np.ndarray:
    lap = cv2.Laplacian(gray.astype(np.float32), cv2.CV_32F)
    e = cv2.boxFilter(lap * lap, -1, (2 * r + 1, 2 * r + 1))
    ix = np.clip(np.round(pts).astype(int), 0, [gray.shape[1] - 1, gray.shape[0] - 1])
    return np.sqrt(e[ix[:, 1], ix[:, 0]])


def _skew(v: np.ndarray) -> np.ndarray:
    z = np.zeros(len(v))
    return np.stack([np.stack([z, -v[:, 2], v[:, 1]], 1), np.stack([v[:, 2], z, -v[:, 0]], 1), np.stack([-v[:, 1], v[:, 0], z], 1)], 1)


def bundle_adjust(K, ref_px, frame, track, obs_px, n_frames, rho0, gyro=(), gyro_sigma=1e-3, init=None, iters=50, huber=1.0, log=print):
    """Levenberg-Marquardt over (R_i, t_i) of frames 1..N-1 and rho of every track.

    Frame 0 is fixed at identity. Internally t is u = t * rho0 and rho is s = rho / rho0,
    so all parameters move projections by ~f px per unit. The inverse depths form a
    diagonal block and are eliminated with the Schur complement. A weak prior s -> 1
    fixes the scale gauge. Huber weights by IRLS.

    `gyro` holds (a, b, D, dt) with D the gyro-measured rotation over dt [s] such that
    R_b = D R_a; each adds the residual (log(R_b R_a^T D^T) + dt * bias) / gyro_sigma, with
    one constant gyro bias [rad/s] fitted alongside. Short-term rotation thus comes from
    the gyro and the long-term drift from the images. This resolves the rotation vs
    translation ambiguity that images alone leave when the scene has little depth range.
    """
    M, nf, n = len(ref_px), n_frames - 1, len(frame)
    fx, fy = K[0, 0], K[1, 1]
    q = (np.linalg.inv(K) @ np.c_[ref_px, np.ones(M)].T).T
    fi = frame - 1
    prior = 1e-4

    if init is None:
        R = np.tile(np.eye(3), (nf, 1, 1))
        u = np.zeros((nf, 3))
        s = np.ones(M)
    else:
        R, u, s = init[0].copy(), init[1] * rho0, init[2] / rho0
    bias = np.zeros(3) if init is None else init[3].copy()
    P = 6 * nf + 3  # frame parameters followed by the gyro bias

    def project(R, u, s):
        X = np.einsum("kab,kb->ka", R[fi], q[track]) + s[track, None] * u[fi]
        P = X @ K.T
        return X, P[:, :2] / P[:, 2:3] - obs_px

    Rfull = lambda R: np.concatenate([np.eye(3)[None], R])

    def gyro_res(R, bias):
        Rf = Rfull(R)
        return np.array(
            [(Rotation.from_matrix(Rf[b] @ Rf[a].T @ D.T).as_rotvec() + dt * bias) / gyro_sigma for a, b, D, dt in gyro]
        ).reshape(-1, 3)

    def cost(r, R, s, bias):
        e = np.linalg.norm(r, axis=1)
        return np.sum(np.where(e < huber, e**2, 2 * huber * e - huber**2)) + prior * np.sum((s - 1) ** 2) + np.sum(gyro_res(R, bias) ** 2)

    lam = 1e-3
    X, r = project(R, u, s)
    c = cost(r, R, s, bias)
    for it in range(iters):
        e = np.linalg.norm(r, axis=1)
        w = np.where(e < huber, 1.0, huber / np.maximum(e, 1e-12))
        # d proj / d X  (2x3)
        iz = 1 / X[:, 2]
        Jp = np.zeros((n, 2, 3))
        Jp[:, 0, 0] = fx * iz
        Jp[:, 1, 1] = fy * iz
        Jp[:, 0, 2] = -fx * X[:, 0] * iz**2
        Jp[:, 1, 2] = -fy * X[:, 1] * iz**2
        Rq = np.einsum("kab,kb->ka", R[fi], q[track])
        Jf = np.concatenate([Jp @ -_skew(Rq), Jp * s[track, None, None]], axis=2)  # (n,2,6): dtheta, du
        Js = np.einsum("kab,kb->ka", Jp, u[fi])  # (n,2)

        Hff = np.zeros((nf, 6, 6))
        np.add.at(Hff, fi, np.einsum("k,kai,kaj->kij", w, Jf, Jf))
        gf = np.zeros((nf, 6))
        np.add.at(gf, fi, np.einsum("k,kai,ka->ki", w, Jf, r))
        Hss = np.bincount(track, w * np.sum(Js * Js, 1), M) + prior
        gs = np.bincount(track, w * np.sum(Js * r, 1), M) + prior * (s - 1)
        Hfs = np.zeros((P, M))
        np.add.at(Hfs, (fi[:, None] * 6 + np.arange(6), track[:, None]), np.einsum("k,kai,ka->ki", w, Jf, Js))

        H = np.zeros((P, P))
        for i in range(nf):
            H[6 * i : 6 * i + 6, 6 * i : 6 * i + 6] = Hff[i]
        g = np.concatenate([gf.ravel(), np.zeros(3)])
        Rf = Rfull(R)
        for (a, b, _, dt), e in zip(gyro, gyro_res(R, bias)):
            # (parameter slice, Jacobian) of this residual; frame 0 is fixed
            blocks = [(slice(6 * (x - 1), 6 * (x - 1) + 3), J) for x, J in ((b, np.eye(3)), (a, -Rf[b] @ Rf[a].T)) if x != 0]
            blocks.append((slice(6 * nf, P), dt * np.eye(3)))
            for ix, Jx in blocks:
                g[ix] += Jx.T @ e / gyro_sigma
                for iy, Jy in blocks:
                    H[ix, iy] += Jx.T @ Jy / gyro_sigma**2
        while True:
            Hd = H + lam * np.diag(np.diag(H) + 1e-9)
            Hsd = Hss * (1 + lam)
            S = Hd - (Hfs / Hsd) @ Hfs.T
            df = -np.linalg.solve(S, g - Hfs @ (gs / Hsd))
            ds = -(gs + Hfs.T @ df) / Hsd
            d = df[: 6 * nf].reshape(nf, 6)
            R_new = Rotation.from_rotvec(d[:, :3]).as_matrix() @ R
            u_new, s_new, bias_new = u + d[:, 3:], s + ds, bias + df[6 * nf :]
            X_new, r_new = project(R_new, u_new, s_new)
            c_new = cost(r_new, R_new, s_new, bias_new)
            if c_new < c:
                lam = max(lam / 3, 1e-7)
                break
            lam *= 4
            if lam > 1e8:
                break
        if lam > 1e8:
            break
        done = (c - c_new) < 1e-7 * c
        R, u, s, bias, X, r, c = R_new, u_new, s_new, bias_new, X_new, r_new, c_new
        if done:
            break
    err = np.linalg.norm(r, axis=1)
    log(f"  LM {it + 1} iterations, median err {np.median(err):.2f} px" + (f", gyro bias {np.round(bias * 1e3, 3)} mrad/s" if gyro else ""))
    return (R, u / rho0, s * rho0, bias), Rotation.from_matrix(R).as_rotvec(), u / rho0, s * rho0, err


def select_focus(tracks: Tracks, center: np.ndarray, radius: float) -> np.ndarray:
    """Tracks near `center` that look in focus: the sharper half of the well-observed ones."""
    n_obs = np.bincount(tracks.track, minlength=len(tracks.rho))
    near = np.linalg.norm(tracks.ref_px - center, axis=1) < radius
    cand = np.flatnonzero(near & (n_obs >= 2))
    if len(cand) == 0:
        raise RuntimeError("no tracked features near the focus point; enlarge --focus-radius")
    s = tracks.sharpness[cand]
    return cand[s >= np.median(s)]


def gyro_stats(session: Session, frames: list[int]):
    """Per frame: motion blur during exposure [px, full res] and the gyro-integrated
    rotation vector since the reference (camera coordinates), NaN without gyro data."""
    fx = session.intrinsics(1.0)[0, 0]
    blur, rotvec = [], []
    t0 = session.frames[frames[0]].mid_exposure_ns
    for n in frames:
        f = session.frames[n]
        R = session.gyro_rotation(f.timestamp_ns, f.timestamp_ns + f.exposure_ns)
        blur.append(np.nan if R is None else Rotation.from_matrix(R).magnitude() * fx)
        R = session.gyro_rotation(t0, f.mid_exposure_ns)
        rotvec.append(np.full(3, np.nan) if R is None else Rotation.from_matrix(R).as_rotvec())
    return np.array(blur), np.array(rotvec)


def align(
    session: Session,
    full: bool = False,
    n_features: int = 6000,
    max_blur_px: float = np.inf,
    focus_radius: float = 0.08,
    focus_distance_mm: float | None = None,
    gyro_sigma: float = 1e-3,
    log=print,
) -> tuple[Alignment, dict]:
    all_frames = list(range(len(session.frames)))
    blur_all, _ = gyro_stats(session, all_frames)
    use = [n for n in all_frames if n == 0 or not blur_all[n] > max_blur_px]
    if len(use) < len(all_frames):
        log(f"skipping {len(all_frames) - len(use)} frames with gyro blur > {max_blur_px} px")

    log(f"developing {len(use)} frames")
    gray = []
    for n in use:
        gray.append(to_gray8(develop(session.frames[n].path, half=not full)))
    scale = 1.0 if full else 0.5
    K = session.intrinsics(scale)

    log("matching features")
    ref_px, matches = match_to_reference(gray, n_features, log)
    ok = [0] + [k + 1 for k, (q, _) in enumerate(matches) if len(q) >= 30]
    if len(ok) < len(use):
        log(f"dropping {len(use) - len(ok)} frames with too few matches")
    matches = [matches[k - 1] for k in ok[1:]]
    use = [use[k] for k in ok]
    frame = np.concatenate([np.full(len(q), n) for n, (q, _) in enumerate(matches, start=1)])
    track = np.concatenate([q for q, _ in matches])
    obs = np.concatenate([p for _, p in matches])

    # drop reference features that never matched, renumber
    ids, track = np.unique(track, return_inverse=True)
    sharp = local_sharpness(gray[0], ref_px[ids])
    # from here on, pixel coordinates are of the ideal (undistorted) pinhole camera
    ref_px = session.undistort_px(ref_px[ids], K)
    obs = session.undistort_px(obs, K)

    diopter = session.frames[0].focus_diopter
    scale_from_af = focus_distance_mm is not None or diopter > 0
    z_focus = focus_distance_mm or (1000 / diopter if diopter > 0 else 1000.0)
    rho0 = 1 / z_focus

    gyro = []
    if gyro_sigma > 0:
        for k in range(1, len(use)):
            D = session.gyro_rotation(session.frames[use[k - 1]].mid_exposure_ns, session.frames[use[k]].mid_exposure_ns)
            if D is not None:
                gyro.append((k - 1, k, D, (session.frames[use[k]].mid_exposure_ns - session.frames[use[k - 1]].mid_exposure_ns) * 1e-9))
    log(f"bundle adjustment: {len(use)} frames, {len(ref_px)} tracks, {len(obs)} observations")
    x, rv, t, rho, err = bundle_adjust(K, ref_px, frame, track, obs, len(use), rho0, gyro, gyro_sigma, log=log)
    inl = err < 3.0
    log(f"  rms {np.sqrt(np.mean(err[inl] ** 2)):.2f} px, {np.sum(~inl)} outliers removed; refitting")
    frame, track, obs = frame[inl], track[inl], obs[inl]
    x, rv, t, rho, err = bundle_adjust(K, ref_px, frame, track, obs, len(use), rho0, gyro, gyro_sigma, init=x, log=log)
    log(f"  rms {np.sqrt(np.mean(err**2)):.2f} px")

    tracks = Tracks(ref_px, sharp, rho, frame, track, obs, err)
    center = session.undistort_px(session.focus_point_px(scale), K)
    radius = focus_radius * gray[0].shape[1]
    focus = select_focus(tracks, center, radius)
    rho_f = float(np.median(rho[focus]))
    # rescale so that the focus plane lies at the AF distance
    k = rho0 / rho_f
    tracks.rho = rho * k
    t_mm = np.vstack([np.zeros(3), t / k])
    rotvec = np.vstack([np.zeros(3), rv])
    log(f"focus plane: {len(focus)} features, {z_focus:.0f} mm" + ("" if scale_from_af else " (scale unknown: AF at infinity)"))

    al = Alignment(K, scale, use, rotvec, t_mm, tracks, rho0, center, radius, focus, scale_from_af)

    blur, gyro_rotvec = gyro_stats(session, use)
    stats = {
        "blur_px": blur,
        "gyro_rotvec": gyro_rotvec,
        "n_obs": np.bincount(frame, minlength=len(use)),
        "rms_px": np.array([np.sqrt(np.mean(err[frame == n] ** 2)) if np.any(frame == n) else np.nan for n in range(len(use))]),
        "ref_gray": gray[0],
    }
    return al, stats
