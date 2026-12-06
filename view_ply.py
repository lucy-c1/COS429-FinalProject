"""View a .ply point cloud. Usage: python view_ply.py scene/output/points.ply"""
import sys
import numpy as np
import open3d as o3d

pcd = o3d.io.read_point_cloud(sys.argv[1])
print(pcd) # prints how many points were loaded

# VGGT/OpenCV axes are y-down; flip y and z so the room is right-side up
"""
[
    [1,0,0,0],
    [0,-1,0,0],
    [0,0,-1,0],
    [0,0,0,1],
]
"""
# Also want to rotate to match camera (approximately 90 degrees CW about z axis)
"""
[
    [0,1,0,0],
    [-1,0,0,0],
    [0,0,1,0],
    [0,0,0,1],
]
"""

A = np.array([
    [0,1,0,0],
    [-1,0,0,0],
    [0,0,1,0],
    [0,0,0,1],
]) @ np.array([
    [1,0,0,0],
    [0,-1,0,0],
    [0,0,-1,0],
    [0,0,0,1],
]) 
print(A)

pcd.transform(A)


o3d.visualization.draw_geometries([pcd], window_name="VGGT point cloud")