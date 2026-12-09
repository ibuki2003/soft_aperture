"""Interactive preview of the synthesis (matplotlib window).

Uses the low-resolution `Preview`, so a change of aperture, focus or exposure only
re-solves the weights and re-warps the cached frames.
"Export" runs the same full-resolution synthesis as `render`.

Left: preview (display orientation). Click to refocus on the features near that point.
Right: camera centers and weights. Click to move the target pupil center.
"""

import os
import sys
import threading
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle
from matplotlib.widgets import Button, Slider

from .align import Alignment, select_focus
from .preview import Preview, parameter_ranges
from .session import Session
from .weights import fit_pupil


class Viewer:
    def __init__(self, args):
        self.args = args
        self.session = Session.load(args.session)
        self.al = Alignment.load(args.out / "alignment.npz")
        self.a = args.view_aperture or self.session.physical_aperture_mm
        self.centers = self.al.centers_mm()[:, :2]
        self.pv = Preview(self.session, self.al, args.preview_width, args.out / "preview_cache.npz")

        self.D = self.session.meta["settings"]["required_aperture_mm"]
        self.apodize = 0.0
        self.ev = 0.0
        self.rho = self.al.rho_focus
        self.center = self.centers.mean(axis=0)
        self.fit = None
        self.shown = None

        self.fig = plt.figure(figsize=(15, 8))
        self.fig.canvas.manager.set_window_title(f"soft-aperture: {args.session.name}")
        self.ax_img = self.fig.add_axes((0.02, 0.22, 0.6, 0.74))
        self.ax_pupil = self.fig.add_axes((0.66, 0.42, 0.32, 0.54))
        self.ax_img.set_axis_off()
        self.text = self.fig.text(0.66, 0.36, "", fontsize=9, va="top", family="monospace")

        (d_lo, d_hi), (near, far) = parameter_ranges(self.al, self.a, self.D)
        self.sl_D = Slider(self.fig.add_axes((0.08, 0.14, 0.5, 0.03)), "D [mm]", d_lo, d_hi, valinit=self.D)
        self.sl_apo = Slider(self.fig.add_axes((0.08, 0.10, 0.5, 0.03)), "apodize", 0.0, 1.0, valinit=0.0)
        self.sl_focus = Slider(
            self.fig.add_axes((0.08, 0.06, 0.5, 0.03)), "focus [mm]", np.log10(near), np.log10(far), valinit=np.log10(1 / self.rho)
        )
        self.sl_focus.valtext.set_text(f"{1 / self.rho:.0f}")
        self.sl_ev = Slider(self.fig.add_axes((0.08, 0.02, 0.5, 0.03)), "EV", -3.0, 3.0, valinit=0.0)
        self.bt_export = Button(self.fig.add_axes((0.66, 0.04, 0.12, 0.06)), "Export (full res)")

        self.sl_D.on_changed(lambda v: self.set(D=v))
        self.sl_apo.on_changed(lambda v: self.set(apodize=v))
        self.sl_focus.on_changed(self.on_focus_slider)
        self.sl_ev.on_changed(lambda v: self.set(ev=v, refit=False, rewarp=False))
        self.bt_export.on_clicked(self.export)
        self.fig.canvas.mpl_connect("button_press_event", self.on_click)

        self.img_artist = None
        self.linear = None
        self.init_pupil()
        # Heavy work (weights, warping) runs on a worker thread that always takes the latest
        # parameters and drops intermediate ones; a GUI timer picks up finished results.
        self.cond = threading.Condition()
        self.request = None
        self.result = None
        threading.Thread(target=self.worker, daemon=True).start()
        self.timer = self.fig.canvas.new_timer(interval=30)
        self.timer.add_callback(self.poll)
        self.timer.start()
        self.update()

    # --- state changes ---

    def set(self, refit=True, rewarp=True, **kw):
        for k, v in kw.items():
            setattr(self, k, v)
        self.update(refit, rewarp)

    def on_focus_slider(self, v):
        self.sl_focus.valtext.set_text(f"{10**v:.0f}")
        self.set(rho=10**-v, refit=False)

    def set_focus_depth(self, depth):
        self.sl_focus.eventson = False
        self.sl_focus.set_val(np.log10(depth))
        self.sl_focus.valtext.set_text(f"{depth:.0f}")
        self.sl_focus.eventson = True
        self.set(rho=1 / depth, refit=False)

    def on_click(self, ev):
        if ev.inaxes is self.ax_pupil and ev.button == 1:
            self.set(center=np.array([ev.xdata, ev.ydata]))
        elif ev.inaxes is self.ax_img and ev.button == 1:
            p = self.pv.display_to_sensor(ev.xdata, ev.ydata) / self.pv.s  # analysis-image (undistorted) pixels
            sel = select_focus(self.al.tracks, p, self.al.focus_radius_px)
            if len(sel) == 0:
                print("no features near that point")
                return
            self.set_focus_depth(1 / float(np.median(self.al.tracks.rho[sel])))

    # --- computation (worker thread) ---

    def worker(self):
        fit = None
        key = None
        while True:
            with self.cond:
                while self.request is None:
                    self.cond.wait()
                req, self.request = self.request, None
            fit_key = (req["D"], req["apodize"], tuple(req["center"]))
            try:
                if fit is None or fit_key != key:
                    fit, key = fit_pupil(self.centers, self.a, req["D"], center=req["center"], apodize=req["apodize"]), fit_key
                linear = self.pv.synthesize(fit.weights, req["rho"])
            except RuntimeError as e:
                fit, key, linear = None, None, str(e)
            with self.cond:
                self.result = (req, fit, linear)

    # --- display (GUI thread) ---

    def update(self, refit=True, rewarp=True):
        req = {"D": self.D, "apodize": self.apodize, "center": self.center.copy(), "rho": self.rho}
        if not refit and not rewarp and self.linear is not None:
            self.show_image()
            return
        with self.cond:
            self.request = req
            self.cond.notify()

    def poll(self):
        with self.cond:
            res, self.result = self.result, None
        if res is None:
            return
        req, fit, linear = res
        if fit is None:
            self.text.set_text(linear)
            self.fig.canvas.draw_idle()
            return
        self.fit, self.linear, self.shown = fit, linear, req
        self.update_pupil()
        self.show_image()

    def show_image(self):
        rgb = self.pv.to_display(self.linear, self.ev)
        if self.img_artist is None:
            self.img_artist = self.ax_img.imshow(rgb)
        else:
            self.img_artist.set_data(rgb)
        f, r = self.fit, self.shown
        self.text.set_text(
            f"D {r['D']:.2f} mm   a {self.a:.2f} mm   apodize {r['apodize']:.2f}\n"
            f"focus {1 / r['rho']:.0f} mm   center ({r['center'][0]:.1f}, {r['center'][1]:.1f}) mm\n"
            f"N_eff {f.n_eff:.1f} / {len(f.weights)}   pupil error {f.rms_error:.1%} (σ {f.smooth:.2f} mm)\n"
            f"\nclick image: refocus   click pupil: move center"
        )
        self.fig.canvas.draw_idle()

    def init_pupil(self):
        ax, c = self.ax_pupil, self.centers
        self.view_patches = [ax.add_patch(Circle(p, self.a / 2, color="C0", alpha=0.05, lw=0)) for p in c]
        self.view_dots = ax.scatter(c[:, 0], c[:, 1], c=np.zeros(len(c)), cmap="magma_r", s=16, ec="k", lw=0.3, zorder=3)
        self.target_patch = ax.add_patch(Circle(self.center, self.D / 2, fill=False, ec="r", ls="--"))
        ax.set_aspect("equal")
        ax.set_title("camera centers [mm] (sensor orientation) / weights", fontsize=9)

    def update_pupil(self):
        f, c, D = self.fit, self.centers, self.shown["D"]
        w = f.weights / f.weights.max()
        for patch, wi in zip(self.view_patches, w):
            patch.set_alpha(0.05 + 0.5 * wi)
        self.view_dots.set_array(f.weights)
        self.view_dots.set_clim(0, f.weights.max())
        self.target_patch.set_center(f.center)
        self.target_patch.set_radius(D / 2)
        lo = np.minimum(c.min(0), f.center - D / 2) - self.a
        hi = np.maximum(c.max(0), f.center + D / 2) + self.a
        self.ax_pupil.set_xlim(lo[0], hi[0])
        self.ax_pupil.set_ylim(hi[1], lo[1])

    def export(self, _):
        from .cli import export

        r = self.shown  # parameters of the displayed preview, which self.fit belongs to
        tag = f"D{r['D']:.1f}_gui"
        print(f"exporting {tag} ...")
        export(self.session, self.al, self.fit, r["rho"], self.a, r["D"], r["apodize"], self.ev, self.args.out, tag)


def run(args) -> None:
    if plt.get_backend().lower() == "tkagg":
        import _tkinter

        # Relocatable Python builds can retain Tcl/Tk's build-time search paths.
        lib = Path(sys.base_prefix) / "lib"
        for name, version, script in (
            ("tcl", _tkinter.TCL_VERSION, "init.tcl"),
            ("tk", _tkinter.TK_VERSION, "tk.tcl"),
        ):
            directory = lib / f"{name}{version}"
            if (directory / script).is_file():
                os.environ.setdefault(f"{name.upper()}_LIBRARY", str(directory))

    viewer = Viewer(args)  # widgets and callbacks stop working once the viewer is garbage-collected
    plt.show()
    del viewer
