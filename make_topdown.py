"""Show a basic top-down map of a VGGT reconstruction.

Usage:
    python make_topdown.py scene/output

Reads points.ply, cameras.npz, and measurements.json (if available).
Uses original files so scale is only applied once.
Assumes the first camera is roughly level; no automatic floor alignment.
"""

import argparse
import json
import os

import numpy as np
import open3d as o3d

# ----------------------------------------------------------------------------------------------------

# read the original reconstruction and the scale
def load_scene(out_dir):
    pcd = o3d.io.read_point_cloud(os.path.join(out_dir, "points.ply"))
    xyz = np.asarray(pcd.points).copy()
    with np.load(os.path.join(out_dir, "cameras.npz")) as cams:
        centers = cams["centers"].copy()
    if len(xyz) == 0 or len(centers) == 0:
        raise ValueError("Need a nonempty point cloud and camera path.")

    # run_vggt adds the camera positions
    if len(xyz) > len(centers) and np.allclose(
        xyz[-len(centers):], centers, atol=6e-6, rtol=0
    ):
        xyz = xyz[:-len(centers)]

    # no saved calibration yet = leave everything in VGGT units
    scale, unit = 1.0, "VGGT units"
    path = os.path.join(out_dir, "measurements.json")
    if os.path.exists(path):
        with open(path) as f:
            saved_scale = json.load(f)["scale_m_per_unit"]
        if saved_scale is not None:
            if not np.isfinite(saved_scale) or saved_scale <= 0:
                raise ValueError("Saved scale must be positive and finite.")
            scale, unit = saved_scale, "meters"

    # same flip as view_ply, so y points up; apply it to the cameras too
    flip = np.array([1, -1, -1])
    return xyz * flip * scale, centers * flip * scale, unit


# roughly remove floor and ceiling points so they do not fill the whole map
def filter_height(xyz):
    xyz = xyz[np.isfinite(xyz).all(axis=1)]
    if len(xyz) == 0:
        raise ValueError("No finite points in the cloud.")
    bottom, top = np.percentile(xyz[:, 1], [10, 85])
    return xyz[(xyz[:, 1] >= bottom) & (xyz[:, 1] <= top)]

# ----------------------------------------------------------------------------------------------------

# make separate geometry so the original 3D cloud and cameras stay unchanged
def make_topdown(xyz, centers):
    xyz = filter_height(xyz).copy()
    if len(xyz) == 0:
        raise ValueError("No points left after height filtering.")
    centers = centers.copy()

    # looking down y means we only need x and z
    xyz[:, 1] = 0
    # lift the path a tiny bit so it is visible over the cloud
    centers[:, 1] = max(np.ptp(xyz, axis=0).max(), 1e-6) * 0.001

    cloud = o3d.geometry.PointCloud()
    cloud.points = o3d.utility.Vector3dVector(xyz)
    cloud.paint_uniform_color([0.5, 0.5, 0.5])

    # connect each camera position to the next one, in frame order
    lines = [[i, i + 1] for i in range(len(centers) - 1)]
    path = o3d.geometry.LineSet()
    path.points = o3d.utility.Vector3dVector(centers)
    path.lines = o3d.utility.Vector2iVector(np.array(lines, dtype=int).reshape(-1, 2))
    path.paint_uniform_color([1.0, 0.4, 0.0])
    return cloud, path


def show_topdown(out_dir):
    xyz, centers, unit = load_scene(out_dir)
    cloud, path = make_topdown(xyz, centers)
    print(f"Coordinates are in {unit}. Gray = scene, orange = camera path.")

    # start looking straight down; dragging can still rotate the view
    o3d.visualization.draw_geometries(
        [cloud, path], window_name=f"Top-down map ({unit})",
        lookat=cloud.get_center(), front=[0, 1, 0], up=[0, 0, -1], zoom=0.7
    )

# ----------------------------------------------------------------------------------------------------

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("out_dir", help="folder written by run_vggt.py")
    args = p.parse_args()
    show_topdown(args.out_dir)
