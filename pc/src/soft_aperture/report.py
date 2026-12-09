"""Diagnostic figures. Image-space plots use the reference image in sensor orientation;
camera positions use reference camera coordinates (x right, y down as in that image)."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle

from .align import Alignment
from .session import Session
from .weights import PupilFit


def _positions(ax, c, labels, title):
    ax.plot(c[:, 0], c[:, 1], "-", color="0.8", lw=0.8)
    ax.scatter(c[:, 0], c[:, 1], c=np.arange(len(c)), cmap="viridis", s=14, zorder=3)
    for (x, y), n in zip(c, labels):
        ax.annotate(str(n), (x, y), fontsize=6, xytext=(2, 2), textcoords="offset points")
    ax.set_aspect("equal")
    ax.set_title(title, fontsize=9)


def alignment_figure(session: Session, al: Alignment, stats: dict, path) -> None:
    fig, axs = plt.subplots(2, 3, figsize=(16, 10))
    tr = al.tracks

    ax = axs[0, 0]
    ax.imshow(stats["ref_gray"], cmap="gray")
    depth = 1 / np.maximum(tr.rho, 1e-9)
    pts = session.distort_px(tr.ref_px, al.K)  # back onto the (distorted) captured image
    sc = ax.scatter(pts[:, 0], pts[:, 1], c=np.log10(depth), s=3, cmap="turbo")
    ax.scatter(*pts[al.focus_tracks].T, s=20, facecolors="none", edgecolors="w", lw=0.6)
    ax.add_patch(Circle(session.distort_px(al.focus_px, al.K), al.focus_radius_px, fill=False, ec="w", ls="--"))
    fig.colorbar(sc, ax=ax, label="log10 depth [mm]", fraction=0.04)
    ax.set_title("reference: features by depth, AF area, focus features (white)", fontsize=9)

    c = al.centers_mm()
    _positions(axs[0, 1], c[:, :2], al.frames, "camera centers (vision) [mm]")
    axs[0, 1].invert_yaxis()
    a = session.physical_aperture_mm
    for p in c[:, :2]:
        axs[0, 1].add_patch(Circle(p, a / 2, fill=False, ec="C0", alpha=0.3, lw=0.6))
    est = np.array([session.frames[n].est_mm for n in al.frames])
    _positions(axs[0, 2], est[:, :2], al.frames, "app on-device estimate [mm] (device coords, y up)")

    ax = axs[1, 0]
    x = np.arange(len(al.frames))
    ax.plot(x, stats["n_obs"], "o-", ms=3, label="matches")
    ax.set_ylabel("matches")
    ax2 = ax.twinx()
    ax2.plot(x, stats["rms_px"], "s-", color="C1", ms=3, label="rms reproj [px]")
    ax2.plot(x, stats["blur_px"], "^-", color="C3", ms=3, label="gyro blur [px, full res]")
    ax2.legend(fontsize=7, loc="upper right")
    ax.set_xticks(x, al.frames, fontsize=6)
    ax.set_xlabel("frame")
    ax.set_title("per frame quality", fontsize=9)

    ax = axs[1, 1]
    for k, name in enumerate("xyz"):
        ax.plot(x, np.degrees(al.rotvec[:, k]), "o-", ms=3, color=f"C{k}", label=f"{name} solved")
        ax.plot(x, np.degrees(stats["gyro_rotvec"][:, k]), "--", color=f"C{k}", label=f"{name} gyro only")
    ax.set_ylabel("rotation from reference [deg]")
    ax.set_xticks(x, al.frames, fontsize=6)
    ax.legend(fontsize=7, ncol=3)
    ax.set_title("rotation (camera axes): solved vs gyro integrated", fontsize=9)

    ax = axs[1, 2]
    ax.hist(np.log10(depth), bins=60, color="0.6", label="all")
    ax.hist(np.log10(depth[al.focus_tracks]), bins=60, color="C3", label="focus")
    ax.axvline(np.log10(1 / al.rho_focus), color="C3", ls="--")
    ax.set_xlabel("log10 depth [mm]")
    ax.legend(fontsize=7)
    ax.set_title("feature depth" + ("" if al.scale_from_af else " (arbitrary scale)"), fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def pupil_figure(al: Alignment, fit: PupilFit, view_diameter: float, target_diameter: float, path) -> None:
    fig, axs = plt.subplots(1, 3, figsize=(16, 5.5))
    c = al.centers_mm()[:, :2]
    ext = [fit.grid_x[0], fit.grid_x[-1], fit.grid_y[-1], fit.grid_y[0]]

    ax = axs[0]
    w = fit.weights / fit.weights.max()
    for p, wi in zip(c, w):
        ax.add_patch(Circle(p, view_diameter / 2, color="C0", alpha=0.05 + 0.5 * wi, lw=0))
    sc = ax.scatter(c[:, 0], c[:, 1], c=fit.weights, cmap="magma_r", s=16, ec="k", lw=0.3, zorder=3)
    ax.add_patch(Circle(fit.center, target_diameter / 2, fill=False, ec="r", ls="--"))
    fig.colorbar(sc, ax=ax, label="weight", fraction=0.04)
    ax.set_xlim(ext[0], ext[1])
    ax.set_ylim(ext[2], ext[3])
    ax.set_aspect("equal")
    ax.set_title(f"views (a={view_diameter:.2f} mm) and target D={target_diameter:.1f} mm [mm]", fontsize=9)

    vmax = max(fit.synthesized.max(), fit.target.max())
    for ax, img, title in (
        (axs[1], fit.synthesized, f"synthesized pupil  N_eff={fit.n_eff:.1f}/{len(c)}"),
        (axs[2], fit.synthesized_lp - fit.target_lp, f"low-passed (σ={fit.smooth:.2f} mm) synthesized - target  rms={fit.rms_error:.1%}"),
    ):
        lim = (0, vmax) if ax is axs[1] else (-vmax / 2, vmax / 2)
        im = ax.imshow(img, extent=ext, cmap="gray" if ax is axs[1] else "RdBu_r", vmin=lim[0], vmax=lim[1])
        ax.add_patch(Circle(fit.center, target_diameter / 2, fill=False, ec="r", ls="--", lw=0.6))
        fig.colorbar(im, ax=ax, fraction=0.04)
        ax.set_title(title, fontsize=9)

    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)
