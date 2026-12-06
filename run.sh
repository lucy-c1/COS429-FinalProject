# run `chmod +x run.sh` first
# run `./run.sh <video file> <num frames>`
rm -rf scene/images 
python extract_frames.py $1 scene/images --num $2
python run_vggt.py scene/images --out scene/output
python find_keypoints.py scene/output
python view_ply.py scene/output/points.ply scene/output/keypoints.ply
