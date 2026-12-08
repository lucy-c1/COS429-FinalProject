"""Recover metric scale for a VGGT reconstruction using two points a known distance apart.

Usage:
    python scale_cloud.py scene/output

The window shows the point cloud plus the numbered keypoints from find_keypoints.py
(yellow = weak, red = strong). In the window:
    shift + left click   pick a point (pick exactly 2)
                         - click on or near a keypoint ball to use that keypoint
                         - click anywhere else on the cloud to use your own point
    drag / scroll        rotate / zoom (ctrl + drag to pan)
    W/S, A/D, E/Q        move forward/back, left/right, up/down   (click the 3D view first)
    arrow keys           rotate the view
    R                    reset the view
Then type the real distance between the two points into the panel on the right and press
"Apply scale" to see the scale. To check it, shift + left click 2 more points whose real distance
you also know: the panel shows the distance between them in meters. If it looks right, press
"Save"; nothing is written before that.

Writes (in the same folder):
    points_metric.ply      point cloud in meters
    cameras_metric.npz     cameras in meters
    measurements.json      the scale factor, plus the measured pair it came from: the two points
                           (keypoint numbers and 3D positions), their real and cloud distances

The window is the CloudViewer from view_ply.py; this file adds the side panel and the picking.
"""

# ----------------------------------------------------------------------------------------------------

import argparse
import os

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui

from measurements import Measurements
from view_ply import CloudViewer

SNAP_RADIUS = 2.0 # a click within this many ball radii of a keypoint (on screen) selects it
CLICK_SLACK = 8 # how many pixels a click may miss a point / keypoint by and still count

PICK_NAMES = ["A", "B"]
PICK_COLORS = [[0.1, 0.4, 1.0], [0.0, 0.7, 0.3]] # A = blue, B = green
MEASURE_NAMES = ["M1", "M2"] # the 2 points measured to check the scale
MEASURE_COLOR = [0.6, 0.2, 0.8] # test scale spheres is purple


# ----------------------------------------------------------------------------------------------------

def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder containing points.ply and cameras.npz from run_vggt.py")
    p.add_argument("--no_keypoints", action="store_true",
                   help="don't show the keypoints from find_keypoints.py")
    return p.parse_args()

def scale_cameras(cams, scale):
    # scale camera data into meters
    extrinsic = cams["extrinsic"].copy() # (S, 3, 4)
    extrinsic[:, :, 3] *= scale # rotations R don't change with scale, only translations t do.
    centers = cams["centers"] * scale # (S, 3)
    intrinsic = cams["intrinsic"] # (S, 3, 3), intrinsics are in pixels, so they don't change
    return extrinsic, intrinsic, centers


def save_scaled(out_dir, pcd, kps, picks, references):
    """Write everything out in meters, using the scale from the measured reference pair.

    picks: the two picked (3D position, keypoint number or -1); references: the Measurements holding that pair.
    """
    scale = references.scale()
    (a, kp_a), (b, kp_b) = picks
    for name, pt, k in [("A", a, kp_a), ("B", b, kp_b)]:
        source = f"keypoint #{k}" if k >= 0 else "your own point"
        print(f"point {name}: {np.round(pt, 4)}  ({source})")

    # scale point cloud (scaling around the origin = first camera, which is fine)
    written = ["points_metric.ply", "cameras_metric.npz", "measurements.json"]
    metric = o3d.geometry.PointCloud(pcd)
    metric.points = o3d.utility.Vector3dVector(np.asarray(pcd.points) * scale)
    o3d.io.write_point_cloud(os.path.join(out_dir, "points_metric.ply"), metric)

    # scale cameras
    cams = np.load(os.path.join(out_dir, "cameras.npz"))
    extrinsic, intrinsic, centers = scale_cameras(cams, scale)
    np.savez(os.path.join(out_dir, "cameras_metric.npz"),
             extrinsic=extrinsic, intrinsic=intrinsic, centers=centers)

    # save the scale factor itself, plus the pair it was measured from: keypoint numbers (-1 = own point),
    # 3D positions in unscaled VGGT units, real and cloud distances
    references.save(os.path.join(out_dir, "measurements.json"))

    print(f"wrote {', '.join(written)} to {out_dir}")


# ----------------------------------------------------------------------------------------------------

class ScalePicker(CloudViewer):
    """The viewer from view_ply.py, plus a panel on the right for the picks and the distance."""

    def __init__(self, out_dir, pcd, kps):
        super().__init__(pcd, kps, title="Scale the cloud")
        self.out_dir = out_dir
        self.picks = [] # up to 2 entries of (3D position in VGGT units, keypoint number or -1)
        self.labels = [] # the "A" / "B" labels drawn in the 3D view
        # the measured reference pair the scale comes from: filled when the user applies the scale,
        # emptied again if the picks or the distance change
        self.references = Measurements()
        self.saved = False # set once the user saves
        self.measure = [] # up to 2 positions (VGGT units) picked after applying, to check the scale
        self.measure_labels = [] # the "M1" / "M2" labels drawn in the 3D view

        # rough size of the cloud per axis (ignoring the outermost 1% of points), to show in meters later
        lo, hi = np.percentile(self.xyz, [1, 99], axis=0)
        self.extent = hi - lo

        self.widget.set_on_mouse(self.on_mouse) # callback that runs for every mouse event over it:
                                                # ex: button presses, releases, drags, etc...
        self.build_panel()
        self.window.add_child(self.panel)
        self.refresh()

    # sync self.scale with self.references.scale()
    @property
    def scale(self):
        """Meters per VGGT unit from the reference pair, or None until the scale is applied."""
        return self.references.scale()

    # ----------------------------------------------------------------------------------------------------

    def build_panel(self):
        # panel = gui.Vert, a layout widget that hold other widgets and stack them vertically
        em = self.window.theme.font_size
        self.panel = gui.Vert(0.5 * em, gui.Margins(em, em, em, em)) # gui.Vert(gap between children, margins)

        self.panel.add_child(gui.Label("1. Pick 2 points"))
        self.panel.add_child(gui.Label("Shift + left click on the cloud. Click on or near a numbered ball to use that keypoint.\n"
                                       "Move: W/S, A/D, E/Q. Rotate: arrows.\n"
                                       "Reset the view: R.\n"
                                       "(click the 3D view on the left first)"))
        # selected points A (blue) and B (green)
        self.pick_labels = [gui.Label(""), gui.Label("")]
        for label, color in zip(self.pick_labels, PICK_COLORS):
            label.text_color = gui.Color(*color)
            self.panel.add_child(label)
            
        # cloud distance between
        self.cloud_dist_label = gui.Label("")
        self.panel.add_child(self.cloud_dist_label)
        
        self.panel.add_fixed(em)
        
        # real distance input
        self.panel.add_child(gui.Label("2. Real distance between them"))
        row = gui.Horiz(0.5 * em) # horizontal layout container, gap
        self.real_dist = gui.NumberEdit(gui.NumberEdit.DOUBLE)
        self.real_dist.set_limits(0, 1000)
        self.real_dist.decimal_precision = 3
        self.real_dist.set_on_value_changed(self.on_dist_changed) # callback runs when the distance input changes
        row.add_child(self.real_dist)
        row.add_child(gui.Label("meters"))
        self.panel.add_child(row)

        self.panel.add_fixed(em)
        
        # apply the scale: shows the result, writes nothing
        self.panel.add_child(gui.Label("3. Apply the scale"))
        self.apply_button = gui.Button("Apply scale")
        self.apply_button.set_on_clicked(self.apply)
        self.panel.add_child(self.apply_button)
        self.scale_label = gui.Label("")
        self.panel.add_child(self.scale_label)

        self.panel.add_fixed(em)

        # measure tool: a second, independent distance to compare against a tape measure
        self.panel.add_child(gui.Label("4. Check"))
        self.panel.add_child(gui.Label("Shift + left click 2 more points\nwhose real distance you know."))
        self.measure_label = gui.Label("")
        self.measure_label.text_color = gui.Color(*MEASURE_COLOR)
        self.panel.add_child(self.measure_label)

        self.panel.add_fixed(em)

        # save the scaled files
        self.panel.add_child(gui.Label("5. Save"))
        self.save_button = gui.Button("Save")
        self.save_button.set_on_clicked(self.save)
        self.panel.add_child(self.save_button)
        self.status = gui.Label("")
        self.panel.add_child(self.status)

        self.panel.add_fixed(em)

        # undo button, for both the picks and the measurements
        self.undo_button = gui.Button("Undo last pick")
        self.undo_button.set_on_clicked(self.undo)
        self.panel.add_child(self.undo_button)

    def on_layout(self, context):
        # 3D view on the left, panel on the right
        r = self.window.content_rect
        width = 20 * self.window.theme.font_size
        self.widget.frame = gui.Rect(r.x, r.y, r.width - width, r.height)
        self.panel.frame = gui.Rect(r.get_right() - width, r.y, width, r.height)

    def refresh(self, status=""):
        # update the panel text to match the current picks
        
        # step 1 pick labels
        for i, label in enumerate(self.pick_labels):
            if i < len(self.picks):
                _, k = self.picks[i]
                label.text = f"Point {PICK_NAMES[i]}: " + (f"keypoint #{k}" if k >= 0 else "your own point")
            else:
                label.text = f"Point {PICK_NAMES[i]}: not picked yet"
                
        # step 1 case after 2 picks, distance in cloud
        if len(self.picks) == 2:
            dist = np.linalg.norm(self.picks[0][0] - self.picks[1][0])
            self.cloud_dist_label.text = f"Distance in the cloud: {dist:.4f} units"
        else:
            self.cloud_dist_label.text = "Distance in the cloud: -"
            
        # undo button only useful if there something to undo, distable otherwise
        self.undo_button.enabled = len(self.picks) > 0 or len(self.measure) > 0
        
        # step 4 measurement labels
        if self.scale is None: # can't convert to meters without a scale
            self.measure_label.text = "Measured: apply the scale first"
        elif len(self.measure) < 2: # need more measurement points
            self.measure_label.text = f"Measured: pick {2 - len(self.measure)} more point(s)"
        else: # have the 2 measurement points
            meters = np.linalg.norm(self.measure[0] - self.measure[1]) * self.scale
            self.measure_label.text = f"Measured M1 to M2: {meters:.3f} m"
            
        # scale sanity check
        if self.scale is None:
            self.scale_label.text = "Scale: not applied yet\n"
        else: # sanity check around size of room
            w, h, d = self.extent * self.scale
            self.scale_label.text = (f"Scale: {self.scale:.4f} m per unit\n"
                                     f"Cloud spans about {w:.2f} x {h:.2f} x {d:.2f} m")
            
        # can save once there is a scale
        self.save_button.enabled = self.scale is not None
        
        # can apply picks once there are 2 picks
        self.apply_button.enabled = len(self.picks) == 2
        
        # status line at the bottom of the panel
        self.status.text = status
        
        self.window.set_needs_layout() # recompute layout
        self.window.post_redraw() # repaint

    # ----------------------------------------------------------------------------------------------------

    def on_mouse(self, event):
        # shift is reserved for picking, everything else moves the camera as usual
        if not event.is_modifier_down(gui.KeyModifier.SHIFT):
            return gui.Widget.EventCallbackResult.IGNORED
        if event.type == gui.MouseEvent.Type.BUTTON_DOWN and event.is_button_down(gui.MouseButton.LEFT):
            self.pick_at(event.x - self.widget.frame.x, event.y - self.widget.frame.y)
        return gui.Widget.EventCallbackResult.CONSUMED

    # generated by claude
    def project(self, points):
        # click gives you a 2D pixel position, but the data is 3D points
        # project converts every 3D point into a pixel position, and then pick_at can check which
        # points landed near the click
        camera = self.widget.scene.camera
        to_clip = camera.get_projection_matrix() @ camera.get_view_matrix()
        clip = np.c_[points, np.ones(len(points))] @ to_clip.T
        depth = clip[:, 3]
        with np.errstate(divide="ignore", invalid="ignore"):
            ndc = clip[:, :2] / depth[:, None] # -1..1 across the view, y up
        frame = self.widget.frame
        pixels = np.c_[(ndc[:, 0] + 1) / 2 * frame.width, (1 - ndc[:, 1]) / 2 * frame.height]
        return pixels, depth

    # generated by claude
    def pick_at(self, x, y):
        """Pick what is drawn at pixel (x, y) of the 3D view: a keypoint if one is close, else the cloud."""
        slack = CLICK_SLACK * self.window.scaling
        click = np.array([x, y])

        # cloud: of the points drawn near the click, take the front ones, then the closest to the click
        cloud_i = None
        pixels, depth = self.project(self.show_xyz)
        off = np.linalg.norm(pixels - click, axis=1)
        near = np.flatnonzero((depth > 0) & (off <= slack))
        if len(near):
            front = near[depth[near] <= 1.1 * depth[near].min()]
            cloud_i = front[np.argmin(off[front])]

        # keypoints: anywhere on the ball (plus some slack) counts, unless it is hidden behind the cloud
        kp = -1
        if len(self.show_kp):
            pixels, kp_depth = self.project(self.show_kp)
            off = np.linalg.norm(pixels - click, axis=1)
            zoom = abs(self.widget.scene.camera.get_projection_matrix()[1, 1])
            with np.errstate(divide="ignore", invalid="ignore"):
                ball_pixels = self.radius * zoom / kp_depth * self.widget.frame.height / 2
            ok = (kp_depth > 0) & (off <= SNAP_RADIUS * ball_pixels + slack)
            if cloud_i is not None:
                ok &= kp_depth <= 1.1 * depth[cloud_i]
            if ok.any():
                kp = int(np.flatnonzero(ok)[np.argmin(off[ok])])

        self.add_pick(kp, cloud_i)

    def add_pick(self, kp, cloud_i):
        # record a pick: keypoint number kp (-1 = none), else cloud point index cloud_i (None = none)
        if kp < 0 and cloud_i is None:
            return self.refresh("Nothing there. Click on the cloud.")

        # position: original VGGT coords, the 3d points map
        # shown: display coords since y, z is flipped
        if kp >= 0:
            position, shown = self.kp_xyz[kp], self.show_kp[kp]
        else:
            position, shown = self.xyz[cloud_i], self.show_xyz[cloud_i]

        # case: picks are measurement picks since scale is already applied
        if self.scale is not None:
            return self.add_measure_point(position, shown)
        
        # case: trying to add more than 2 points when scale has not been applied
        if len(self.picks) == 2:
            return self.refresh("Already 2 points. Apply the scale, or undo to change one.")

        # case: same scale point chosen
        if self.picks and np.array_equal(self.picks[0][0], position):
            return self.refresh("That is the same point as A. Pick a different one.")

        # add to picks array, mark it in the 3D view, and update the panel
        i = len(self.picks)
        self.picks.append((position, kp)) # kp is -1 if clicked on own point
        self.references = Measurements()
        self.add_ball(f"pick_{i}", shown, 1.5 * self.radius, PICK_COLORS[i]) # a ball slightly bigger than a keypoint ball, so it also wraps a picked keypoint
        self.labels.append(self.widget.add_3d_label(shown, PICK_NAMES[i]))
        self.refresh()

    def add_measure_point(self, position, shown):
        # record a measurement pick
        if len(self.measure) == 2: # a third click starts a new measurement
            self.clear_measure()
        if self.measure and np.array_equal(self.measure[0], position):
            return self.refresh("That is the same point as M1. Pick a different one.")
        
        # add to picks array, mark it in the 3D view, and update the panel with meter measurements
        i = len(self.measure)
        self.measure.append(position)
        self.add_ball(f"measure_{i}", shown, 1.5 * self.radius, MEASURE_COLOR)
        self.measure_labels.append(self.widget.add_3d_label(shown, MEASURE_NAMES[i]))
        if len(self.measure) == 2:
            meters = np.linalg.norm(self.measure[0] - self.measure[1]) * self.scale
            print(f"measured M1 to M2: {meters:.4f} m")
        self.refresh()

    def remove_measure_point(self):
        self.measure.pop()
        self.widget.scene.remove_geometry(f"measure_{len(self.measure)}")
        self.widget.remove_3d_label(self.measure_labels.pop())

    def clear_measure(self):
        while self.measure:
            self.remove_measure_point()
            
    def remove_pick_point(self):
        self.picks.pop()
        self.references = Measurements() # the applied scale no longer matches the picks
        self.widget.scene.remove_geometry(f"pick_{len(self.picks)}")
        self.widget.remove_3d_label(self.labels.pop())

    def undo(self):
        if self.measure: # measurement picks come last, so they are undone first
            self.remove_measure_point()
            return self.refresh()
        
        if not self.picks:
            return
        
        self.remove_pick_point()
        self.refresh()

    def apply(self):
        # when apply scale button is clicked
        real_dist = self.real_dist.double_value
        if len(self.picks) != 2:
            return self.refresh("Pick 2 points first.")
        if real_dist <= 0:
            return self.refresh("Type the real distance first.")

        # one reference pair: its keypoint numbers (-1 = own point), real distance and cloud distance
        (a, kp_a), (b, kp_b) = self.picks
        cloud_dist = float(np.linalg.norm(a - b)) # distance in VGGT's arbitrary units
        self.references = Measurements()
        self.references.add(kp_a, kp_b, real_dist, cloud_dist, a, b)
        print(f"cloud distance: {cloud_dist:.4f} units  ->  real distance: {real_dist:.4f} m")
        print(f"scale factor: {self.scale:.4f} m per unit")
        self.refresh("Scale applied. Check it with a\nmeasurement, or press Save.")

    def on_dist_changed(self, value):
        # a scale already on screen was computed from the old distance: make the user apply again
        if self.scale is not None and value != self.references.get_pairs()[0]["real"]:
            self.references = Measurements()
            self.refresh("Distance changed. Apply the scale again.")

    def save(self):
        if self.scale is None:
            return self.refresh("Apply the scale first.")
        save_scaled(self.out_dir, self.pcd, self.kps, self.picks, self.references)
        self.saved = True
        self.refresh(f"Saved to {self.out_dir}.\nYou can close the window.")


# ----------------------------------------------------------------------------------------------------

def main():
    args = parse_args()
    ply_path = os.path.join(args.out_dir, "points.ply")
    kp_path = os.path.join(args.out_dir, "keypoints.ply")

    pcd = o3d.io.read_point_cloud(ply_path)
    print(f"loaded {len(pcd.points):,} points from {ply_path}")

    kps = None
    if not args.no_keypoints and os.path.exists(kp_path):
        kps = o3d.io.read_point_cloud(kp_path)
        print(f"loaded {len(kps.points)} keypoints from {kp_path}")
    elif not args.no_keypoints:
        print(f"no {kp_path} (run find_keypoints.py to get keypoints) -> picking on the cloud only")

    gui.Application.instance.initialize()
    picker = ScalePicker(args.out_dir, pcd, kps)
    gui.Application.instance.run()      # blocks until the window is closed

    if not picker.saved:
        raise SystemExit("Window closed without saving. Nothing was written.")


if __name__ == "__main__":
    main()
