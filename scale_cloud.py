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

The window is the CloudViewer from view_ply.py, which also works out what was clicked;
this file adds the side panel and decides what to do with each pick.
"""

# ----------------------------------------------------------------------------------------------------

import argparse
import os

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui

from measurements import Measurements
from view_ply import CloudViewer, PickedPoints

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
    scale = references.get_scale()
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
        # the 2 reference points A and B: entries of (3D position in VGGT units, keypoint number or -1)
        self.picks = PickedPoints(self, "pick", PICK_NAMES, PICK_COLORS)
        # the measured reference pair the scale comes from: filled when the user applies the scale,
        # emptied again if the picks or the distance change
        self.references = Measurements()
        self.saved = False # set once the user saves
        # the 2 points M1 and M2 picked after applying, to check the scale
        self.measure = PickedPoints(self, "measure", MEASURE_NAMES, [MEASURE_COLOR, MEASURE_COLOR])

        # rough size of the cloud per axis (ignoring the outermost 1% of points), to show in meters later
        lo, hi = np.percentile(self.xyz, [1, 99], axis=0)
        self.extent = hi - lo

        self.widget.set_on_mouse(self.on_mouse) # callback that runs for every mouse event over it:
                                                # ex: button presses, releases, drags, etc...
        self.build_panel()
        self.refresh()

    # sync self.scale with self.references.get_scale()
    @property
    def scale(self):
        """Meters per VGGT unit from the reference pair, or None until the scale is applied."""
        return self.references.get_scale()

    # ----------------------------------------------------------------------------------------------------

    def build_panel(self):
        em = self.add_side_panel() # empty self.panel on the right of the 3D view (see CloudViewer). em = font size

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

    def refresh(self, status=""):
        # update the panel text to match the current picks
        
        # step 1 pick labels
        for i, label in enumerate(self.pick_labels):
            label.text = f"Point {PICK_NAMES[i]}: {self.picks.describe(i)}" # keypoint #, your own point, or not picked yet
                
        # step 1 case after 2 picks, distance in cloud
        if len(self.picks) == 2:
            self.cloud_dist_label.text = f"Distance in the cloud: {self.picks.distance():.4f} units"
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
            meters = self.measure.distance() * self.scale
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
        
        self.redraw() # recompute layout and repaint (see CloudViewer)

    # ----------------------------------------------------------------------------------------------------

    def add_pick(self, kp, cloud_i):
        # called by CloudViewer for every shift + left click
        # kp: keypoint number (-1 = none). cloud_i: cloud point index (None = none)

        # position: original VGGT coords, the 3d points map
        # shown: display coords since y, z is flipped
        position, shown = self.pick_position(kp, cloud_i)
        if position is None:
            return self.refresh("Nothing there. Click on the cloud.")

        # case: picks are measurement picks since scale is already applied
        if self.scale is not None:
            return self.add_measure_point(position, shown, kp)
        
        # case: trying to add more than 2 points when scale has not been applied
        if len(self.picks) == 2:
            return self.refresh("Already 2 points. Apply the scale, or undo to change one.")

        # case: same scale point chosen
        if self.picks.contains(position):
            return self.refresh("That is the same point as A. Pick a different one.")

        # add to picks, mark it in the 3D view, and update the panel
        self.picks.add(position, shown, kp) # kp is -1 if clicked on own point
        self.references = Measurements()
        self.refresh()

    def add_measure_point(self, position, shown, kp):
        # record a measurement pick
        if len(self.measure) == 2: # a third click starts a new measurement
            self.measure.clear()
        if self.measure.contains(position):
            return self.refresh("That is the same point as M1. Pick a different one.")
        
        # add to measure points, mark it in the 3D view, and update the panel with meter measurements
        self.measure.add(position, shown, kp)
        if len(self.measure) == 2:
            print(f"measured M1 to M2: {self.measure.distance() * self.scale:.4f} m")
        self.refresh()

    def undo(self):
        if self.measure: # measurement picks come last, so they are undone first
            self.measure.remove_last()
            return self.refresh()
        
        if not self.picks:
            return
        
        self.picks.remove_last()
        self.references = Measurements() # the applied scale no longer matches the picks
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
        save_scaled(self.out_dir, self.pcd, self.kps, self.picks.points, self.references)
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
