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


#o3d.visualization.draw_geometries([pcd], window_name="VGGT point cloud")
o3d.visualization.draw_geometries(geometries)