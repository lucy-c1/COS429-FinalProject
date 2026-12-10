"""Make a top-down image from the reconstruction.

Usage: python make_topdown.py scene/output

Shift + left click 3 spread-out floor points, then press Q.
Shift + right click undoes a pick. The floor points should form a triangle.
Writes topdown.png in the same folder.

Uses the scale in measurements.json if available, otherwise stays in VGGT units.
"""
import argparse
import json
import os

import cv2
import numpy as np
import open3d as o3d

MAP_SIZE = 900
FLIP = np.array([1, -1, -1]) # same display flip as view_ply.py

# ----------------------------------------------------------------------------------------------------

# read originals so we do not accidentally scale the metric files again
def load_scene(out_dir):
    cloud = o3d.io.read_point_cloud(os.path.join(out_dir, "points.ply"))
    with np.load(os.path.join(out_dir, "cameras.npz")) as cams:
        centers = cams["centers"].copy()
    xyz = np.asarray(cloud.points)
    if len(xyz) < 3 or len(centers) == 0 or not np.isfinite(centers).all():
        raise ValueError("Need a point cloud and valid camera positions.")

    # run_vggt appends the camera positions; remove those from the scene
    if len(xyz) > len(centers) and np.allclose(xyz[-len(centers):], centers, atol=6e-6, rtol=0):
        cloud = cloud.select_by_index(list(range(len(xyz) - len(centers))))
    cloud.remove_non_finite_points()
    if len(cloud.points) < 3:
        raise ValueError("Too few valid points.")

    scale, unit = 1.0, "VGGT units"
    path = os.path.join(out_dir, "measurements.json")
    if os.path.exists(path):
        with open(path) as f:
            saved = json.load(f)["scale_m_per_unit"]
        if saved is not None:
            if not np.isfinite(saved) or saved <= 0:
                raise ValueError("Saved scale must be positive and finite.")
            scale, unit = saved, "meters"
    cloud.points = o3d.utility.Vector3dVector(np.asarray(cloud.points) * scale)
    return cloud, centers * scale, unit


# let us choose the floor instead of guessing which plane it is
def pick_floor(cloud):
    shown = o3d.geometry.PointCloud(cloud)
    shown.points = o3d.utility.Vector3dVector(np.asarray(cloud.points) * FLIP)
    viewer = o3d.visualization.VisualizerWithEditing()
    if not viewer.create_window(window_name="Pick 3 floor points, then Q"):
        raise RuntimeError("Could not open the floor picker.")
    viewer.add_geometry(shown)
    print("Shift-click 3 spread-out FLOOR points, then press Q.")
    viewer.run()
    indices = viewer.get_picked_points()
    viewer.destroy_window()
    if len(indices) != 3:
        raise ValueError("Need exactly 3 floor points.")
    return np.asarray(cloud.points)[indices].copy() # original coords, not the display flip


# use the selected floor as z=0; transform the camera path the same way
def align_floor(xyz, centers, floor):
    a, b, c = floor
    x = b - a
    z = np.cross(x, c - a) # perpendicular to the floor
    if np.linalg.norm(x) < 1e-10 or np.linalg.norm(z) <= 1e-6*np.linalg.norm(x)*np.linalg.norm(c-a):
        raise ValueError("Pick floor points farther apart and not in a line.")
    x /= np.linalg.norm(x)
    z /= np.linalg.norm(z)
    if np.median((centers - a) @ z) < 0:
        z = -z # cameras should be above the floor
    rotation = np.array([x, np.cross(z, x), z])
    return (xyz - a) @ rotation.T, (centers - a) @ rotation.T

# ----------------------------------------------------------------------------------------------------

# count points from above, then draw the camera path on the same image
def save_map(path, xyz, centers, unit):
    xy = xyz[:, :2]
    lo = np.minimum(xy.min(axis=0), centers[:, :2].min(axis=0))
    hi = np.maximum(xy.max(axis=0), centers[:, :2].max(axis=0))
    size = (hi - lo).max()
    if size < 1e-10:
        raise ValueError("Map has no horizontal extent.")
    # square bounds keep distances the same scale in both directions
    middle = (lo + hi) / 2
    lo, hi = middle - size*.55, middle + size*.55
    counts, _, _ = np.histogram2d(xy[:, 1], xy[:, 0], bins=MAP_SIZE,
                                 range=((lo[1], hi[1]), (lo[0], hi[0])))
    brightness = np.log1p(counts) / np.log1p(counts.max())
    gray = (255 - 220*brightness[::-1]).astype(np.uint8) # image rows go down, so flip y
    image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)

    pixels = (centers[:, :2] - lo) / (hi - lo) * (MAP_SIZE - 1)
    pixels[:, 1] = MAP_SIZE - 1 - pixels[:, 1]
    track = np.rint(pixels).astype(np.int32).reshape(-1, 1, 2)
    if len(track) > 1:
        cv2.polylines(image, [track], False, (0, 120, 255), 2)
    cv2.circle(image, tuple(track[0, 0]), 5, (0, 150, 0), -1)
    cv2.circle(image, tuple(track[-1, 0]), 5, (160, 0, 160), -1)
    cv2.putText(image, f"Map width: {size*1.1:.2f} {unit}", (15, 25),
                cv2.FONT_HERSHEY_SIMPLEX, .5, (0, 0, 0), 1)
    if not cv2.imwrite(path, image):
        raise OSError(f"Could not save {path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder written by run_vggt.py")
    args = p.parse_args()
    cloud, centers, unit = load_scene(args.out_dir)
    floor = pick_floor(cloud)
    xyz, centers = align_floor(np.asarray(cloud.points), centers, floor)

    # leave out points near the floor and ceiling so they do not fill the map
    height = np.percentile(xyz[:, 2], 98)
    xyz = xyz[(xyz[:, 2] > height*.03) & (xyz[:, 2] < height*.95)]
    if len(xyz) == 0:
        raise ValueError("No points above the selected floor. Check the floor picks.")
    path = os.path.join(args.out_dir, "topdown.png")
    save_map(path, xyz, centers, unit)
    print(f"wrote {path}. Orange = path, green = start, purple = end.")


if __name__ == "__main__":
    main()
