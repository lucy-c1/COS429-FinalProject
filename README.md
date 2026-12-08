# COS429-FinalProject

### Setup

Creating the virtual environment:
```
conda create -n vggt python=3.11 -y
conda activate vggt
pip install torch torchvision scipy
pip install git+https://github.com/facebookresearch/vggt.git

// for viewing the 3d point map
pip install open3d
```

Install the following:
```
// for viewing the 3d point map
brew install libusb
```

### Running the files

To run the files:
1. Drop your `room.mov` file alongside the scripts. Run `rm -r scene/images` if reusing same folder from prev run
2. Run `python extract_frames.py room.mov scene/images --num 20` to convert video into frames
3. Run `python run_vggt.py scene/images --out scene/output` to run VGGT
4. To view the 3d reconstruction and interact with it: `python view_ply.py scene/output/points.ply`
5. Run `python find_keypoints.py scene/output` to find keypoints. View them on the cloud with `python view_ply.py scene/output/points.ply scene/output/keypoints.ply`
6. Run `python scale_cloud.py scene/output` to scale the cloud to meters (see "Scaling the cloud" below)
7. Run `python view_ply.py scene/output/points_metric.ply scene/output/keypoints.ply --measure` to view the scaled cloud and measure real distances in it (see "Measuring distances" below)

Steps 1-5 can be run in one go with `./run.sh <video file> <num frames>` (run `chmod +x run.sh` first).

### Viewer controls

These work in both `view_ply.py` and `scale_cloud.py`:

| Input | Action |
|---|---|
| drag / scroll | rotate / zoom |
| ctrl + drag | pan |
| `W` / `S` | move forward / back |
| `A` / `D` | move left / right |
| `E` / `Q` | move up / down |
| arrow keys | rotate the view |
| `R` | reset the view |

If the keys do nothing, click the 3D view once first. Keypoints show up as numbered balls, colored yellow (weak) to red (strong).

### Scaling the cloud

`scale_cloud.py` opens the viewer with a panel on the right. The panel walks through 5 steps:

1. **Pick 2 points** whose real distance you know, with shift + left click. Clicking on or near a keypoint ball uses that keypoint; clicking anywhere else on the cloud uses your own point. The picks are marked A and B.
2. **Type the real distance** between them, in meters.
3. Press **Apply scale**. The panel shows the scale (meters per VGGT unit) and roughly how big the cloud is in meters at that scale. Nothing is written yet.
4. **Check it** (optional): shift + left click 2 more points whose real distance you also know. The panel shows the distance between them (M1 to M2) in meters, to compare against your own measurement. A third click starts a new measurement.
5. Press **Save**, then close the window.

"Undo last pick" removes the most recent point (a check point first, then B, then A). Changing the picks or the distance after applying clears the scale, so apply again before saving.

Saving writes these into `scene/output`:

| File | Contents |
|---|---|
| `points_metric.ply` | point cloud in meters |
| `cameras_metric.npz` | cameras in meters |
| `measurements.json` | the scale factor, plus the pair it came from: keypoint numbers (-1 = your own point), 3D positions, real distance and cloud distance |

For a more reliable scale, pick points that are far apart, and prefer keypoints over your own points.

### Measuring distances

Adding `--measure` to `view_ply.py` opens a panel on the right for measuring. The scaled cloud (`points_metric.ply`) looks the same as before scaling, since scaling only changes the units; what is new is that distances are in meters.

Shift + left click 2 points (on or near a keypoint ball, or anywhere on the cloud) and the panel shows the distance between them. A third click starts a new measurement, and "Undo last pick" removes the last point. Nothing is written.

Distances are in meters when the folder has been through `scale_cloud.py` (it reads the scale from `measurements.json`, which is also how `keypoints.ply` gets lined up with the scaled cloud). Without that, `--measure` still works but shows distances in VGGT units.
