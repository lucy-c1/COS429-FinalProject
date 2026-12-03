# COS429-FinalProject

### Setup

Creating the virtual environment:
```
conda create -n vggt python=3.11 -y
conda activate vggt
pip install torch torchvision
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
4. To view the 3d reconstruction and interact with it: `python view_ply.py scene/output/points.ply`# COS429-FinalProject
