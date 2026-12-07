"""
View a .ply point cloud. Usage: python view_ply.py scene/output/points.ply
Also takes in keypoint point cloud: python view_ply.py scene/output/points.ply scene/output/keypoints.ply

In the window:
    drag / scroll        rotate / zoom (ctrl + drag to pan)
    W/S, A/D, E/Q        move forward/back, left/right, up/down
    arrow keys           rotate the view
    R                    reset the view
(if the keys do nothing, click the 3D view once first)

The window itself is the CloudViewer class, which scale_cloud.py builds on.

In general, my understanding of how gui works:
1. You have 3D points (numpy arrays).
2. You make geometry from them (`PointCloud`, `TriangleMesh`, `LineSet`).
3. You make a material that says how to draw it (`MaterialRecord`).
4. You add the geometry and material to a scene with `add_geometry`.
5. The scene is the `.scene` of a `SceneWidget` you created (a property of widget).
6. You add the widget to a window.

And then callbacks you register (set_on_layout, set_on_key, set_on_mouse, set_on_tick_event)
are how the program responds to resizing, keys, clicks, etc...
"""
import sys
import time

import numpy as np
import open3d as o3d
import open3d.visualization.gui as gui
import open3d.visualization.rendering as rendering

# ----------------------------------------------------------------------------------------------------

KEYPOINT_SIZE = 0.005 # keypoint ball radius, as a fraction of the scene size
MOVE_STEP = 0.02 # fraction of the scene size moved per key press
TURN_STEP = 5 # degrees rotated per key press

FLIP = np.array([1.0, -1.0, -1.0]) # VGGT/OpenCV axes are y-down; flip y and z so the room is right-side up

MOVE_KEYS = { # key -> steps (forward, right, up)
    gui.KeyName.W: (1, 0, 0), gui.KeyName.S: (-1, 0, 0),
    gui.KeyName.D: (0, 1, 0), gui.KeyName.A: (0, -1, 0),
    gui.KeyName.E: (0, 0, 1), gui.KeyName.Q: (0, 0, -1),
}
TURN_KEYS = { # key -> steps the camera swings (to the right, upward) around what it looks at
    gui.KeyName.RIGHT: (1, 0), gui.KeyName.LEFT: (-1, 0),
    gui.KeyName.UP: (0, 1),    gui.KeyName.DOWN: (0, -1),
}

# ----------------------------------------------------------------------------------------------------

class CloudViewer:
    """Window showing a point cloud, plus keypoints as numbered balls, with keyboard navigation.

    pcd / kps are Open3D point clouds in VGGT coordinates (kps is optional).
    Call gui.Application.instance.initialize() before creating one, and .run() after.
    """

    def __init__(self, pcd, kps=None, title="VGGT point cloud"):
        self.pcd = pcd
        self.kps = kps
        self.xyz = np.asarray(pcd.points).copy() # (N, 3)
        if kps is not None:
            self.kp_xyz = np.asarray(kps.points).copy()
        else:
            self.kp_xyz = np.zeros((0, 3))

        # flip y and z so the room is right-side up
        self.show_xyz = self.xyz * FLIP
        self.show_kp = self.kp_xyz * FLIP

        # ball size and key step relative to the scene, so they feel the same whatever VGGT's scale is
        lo, hi = np.percentile(self.xyz, [5, 95], axis=0) # lo is ~[xmin, ymin, zmin] and hi is ~[xmax, ymax, zmax]
        self.size = np.linalg.norm(hi - lo) # scene diagonal size
        self.radius = KEYPOINT_SIZE * self.size

        self.window = gui.Application.instance.create_window(title, 1400, 900)
        self.build_scene()
        # need to set a callback because scale_cloud.py has two children in the window!
        self.window.set_on_layout(self.on_layout) # callback runs whenever the window needs to arrange its contents:
                                                  # ex: when it first appears and whenever it's resized
        self.window.add_child(self.widget) # from build_scene

        # the window doesn't draw itself until something happens (mouse move, key press), so it would
        # open as a blank gray screen: keep asking for a redraw for the first 2 seconds
        self.redraw_until = time.time() + 2
        self.window.set_on_tick_event(self.on_tick) # callback runs repeatedly while the app is running, on every pass through the event loop

    def build_scene(self):
        # create widget + scene, a property of widget
        self.widget = gui.SceneWidget()
        self.widget.scene = rendering.Open3DScene(self.window.renderer)
        # self.widget.scene.set_background([1, 1, 1, 1])
        self.widget.scene.view.set_post_processing(False) # show the stored colors as they are, otherwise renderer would change it
        self.widget.set_on_key(self.on_key) # callback called on every key press and release

        # build geometry and material and add to the scene
        show = o3d.geometry.PointCloud()
        show.points = o3d.utility.Vector3dVector(self.show_xyz) # use the flipped y, z
        show.colors = self.pcd.colors # reuses the colors from the original point cloud
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit" # creates material that draws each point in its stored color, with no lighting
        mat.point_size = 3 * self.window.scaling # sets each point to 3 pixels, multiplied by the display's scaling factor
        self.widget.scene.add_geometry("cloud", show, mat) # adds the point cloud to the scene under the name "cloud" with that material

        # keypoints: a numbered ball each, in the colors from keypoints.ply (red if it has none)
        if len(self.show_kp):
            if self.kps.has_colors():
                kp_rgb = np.asarray(self.kps.colors)
            else:
                red = [1.0, 0.0, 0.0]
                kp_rgb = np.tile(red, (len(self.show_kp), 1)) # one red row per keypoint
            for k, (p, c) in enumerate(zip(self.show_kp, kp_rgb)):
                self.add_ball(f"keypoint_{k}", p, self.radius, c)
                self.widget.add_3d_label(p, str(k)) # puts a label showing the keypoint's number at that keypoint's position

        # save the size of the displayed cloud and then point the camera at it
        self.bounds = show.get_axis_aligned_bounding_box()
        self.reset_view()

    def add_ball(self, name, center, radius, color):
        # geometry: low-poly sphere built at the origin, then moved to center
        ball = o3d.geometry.TriangleMesh.create_sphere(radius=radius, resolution=10)
        ball.translate(center)
        
        # material: unlit, so the whole ball is exactly `color`
        mat = rendering.MaterialRecord()
        mat.shader = "defaultUnlit"
        mat.base_color = [*color, 1.0]
        
        # add ball to scene
        self.widget.scene.add_geometry(name, ball, mat)

    def reset_view(self):
        # puts the camera back at a starting view that shows the whole cloud
        self.widget.setup_camera(60, self.bounds, self.bounds.get_center())

    def on_layout(self, context):
        # 3D view always fills the whole window, and it follows when resized
        self.widget.frame = self.window.content_rect

    def on_tick(self):
        # keep forcing redraws until redraw_until, then go idle
        if time.time() > self.redraw_until:
            return False # nothing to redraw
        self.window.set_needs_layout()
        return True # redraw

    # generated by claude
    def on_key(self, event):
        if event.type != gui.KeyEvent.Type.DOWN:
            return gui.Widget.EventCallbackResult.IGNORED
        if event.key == gui.KeyName.R:
            self.reset_view()
            self.widget.force_redraw()
            return gui.Widget.EventCallbackResult.CONSUMED
        if event.key not in MOVE_KEYS and event.key not in TURN_KEYS:
            return gui.Widget.EventCallbackResult.IGNORED

        # where the camera is and which way it faces (columns of its pose: right, up, backward, position)
        pose = np.asarray(self.widget.scene.camera.get_model_matrix(), dtype=float)
        right, up, forward, eye = pose[:3, 0], pose[:3, 1], -pose[:3, 2], pose[:3, 3]
        # the point straight ahead that mouse-drag rotation turns around
        ahead = np.linalg.norm(np.asarray(self.widget.center_of_rotation, dtype=float) - eye) or self.size
        center = eye + ahead * forward

        if event.key in MOVE_KEYS:
            f, r, u = MOVE_KEYS[event.key]
            step = MOVE_STEP * self.size * (f * forward + r * right + u * up)
            eye, center = eye + step, center + step
        else:
            # swing the camera around the point it is looking at
            to_right, upward = TURN_KEYS[event.key]
            angle = np.radians(TURN_STEP)
            turn = o3d.geometry.get_rotation_matrix_from_axis_angle((to_right * up - upward * right) * angle)
            eye, up = center + turn @ (eye - center), turn @ up

        self.widget.look_at(center, eye, up)
        self.widget.center_of_rotation = center
        self.widget.force_redraw()
        return gui.Widget.EventCallbackResult.CONSUMED

# ----------------------------------------------------------------------------------------------------

def main():
    pcd = o3d.io.read_point_cloud(sys.argv[1])
    print(pcd) # prints how many points were loaded

    kps = None
    if len(sys.argv) > 2:
        kps = o3d.io.read_point_cloud(sys.argv[2])
        print(kps)

    print("Keys: W/S forward/back, A/D left/right, E/Q up/down, arrows rotate, R reset")
    gui.Application.instance.initialize()
    CloudViewer(pcd, kps)
    gui.Application.instance.run()   # blocks until the window is closed


if __name__ == "__main__":
    main()
