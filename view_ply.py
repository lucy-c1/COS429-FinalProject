"""
View a .ply point cloud. Usage: python view_ply.py scene/output/points.ply
Also takes in keypoint point cloud: python view_ply.py scene/output/points.ply scene/output/keypoints.ply
"""
import sys
import numpy as np
import open3d as o3d

KEYPOINT_SIZE = 0.005

pcd = o3d.io.read_point_cloud(sys.argv[1])
print(pcd) # prints how many points were loaded

# VGGT/OpenCV axes are y-down; flip y and z so the room is right-side up
A = np.diag([1,-1,-1,1])

pcd.transform(A)

geometries = [pcd]

if len(sys.argv) > 2:
    kps = o3d.io.read_point_cloud(sys.argv[2])
    kps.transform(A) # same transform, so they stay on the cloud
    print(kps)

    # sphere size relative to the scene, so it looks the same whatever VGGT's scale is
    xyz = np.asarray(pcd.points)
    lo, hi = np.percentile(xyz, [5, 95], axis=0)
    radius = KEYPOINT_SIZE * np.linalg.norm(hi - lo)

    colors = np.asarray(kps.colors) if kps.has_colors() else np.tile([1.0, 0.0, 0.0], (len(kps.points), 1))
    for p, c in zip(np.asarray(kps.points), colors):
        s = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=10)
        s.translate(p)
        s.paint_uniform_color(c)
        s.compute_vertex_normals() # for shading
        geometries.append(s)


MOVE_STEP = 0.02 # fraction of the scene size moved per key press
TURN_STEP = 40   # rotation per key press, in "pixels of mouse drag"

xyz = np.asarray(pcd.points)
lo, hi = np.percentile(xyz, [5, 95], axis=0)
step = MOVE_STEP * np.linalg.norm(hi - lo)

vis = o3d.visualization.VisualizerWithKeyCallback()
vis.create_window(window_name="VGGT point cloud")
for g in geometries:
    vis.add_geometry(g)


def move(forward=0.0, right=0.0, up=0.0):
    def callback(vis):
        vis.get_view_control().camera_local_translate(forward * step, right * step, up * step)
        return False
    return callback


def turn(x=0.0, y=0.0):
    def callback(vis):
        vis.get_view_control().rotate(x * TURN_STEP, y * TURN_STEP)
        return False
    return callback


# GLFW key codes: arrows are 262 (right), 263 (left), 264 (down), 265 (up)
keys = {
    ord("W"): move(forward=1), ord("S"): move(forward=-1),
    ord("D"): move(right=1),   ord("A"): move(right=-1),
    ord("E"): move(up=1),      ord("Q"): move(up=-1),
    263: turn(x=1),  262: turn(x=-1),
    265: turn(y=1),  264: turn(y=-1),
}
for key, callback in keys.items():
    vis.register_key_callback(key, callback)

print("Keys: W/S forward/back, A/D left/right, E/Q up/down, arrows rotate, R reset, Esc quit")
vis.run()
vis.destroy_window()