# run `chmod +x vggt.sh` first
# run `./vggt.sh`

run_vggt(){
    # create folder to store the scene from this video
    video_path=$1 
    vid="${video_path#*/}" 
    folder="test_scenes/${vid%".mov"*}"

    echo -e "Folder: $folder\n"

    # clear the directory or create it if not already existing
    rm -rf $folder
    mkdir $folder

    python extract_frames.py $1 "${folder}/images" --num $2 
    python run_vggt.py "${folder}/images" --out "${folder}/output" --max_points 10000000 --conf_pct 5

    echo -e "\n$folder done\n"
}

# test videos: VGGT takes a while on long videos, so comment out what you don't need to run on
run_vggt test_videos/Fine601_1.mov 50
run_vggt test_videos/Fine601_2.mov 50
run_vggt test_videos/Frist209_1.mov 50
run_vggt test_videos/Frist209_2.mov 50
run_vggt test_videos/McDonnell104_1.mov 50
run_vggt test_videos/McDonnell104_2.mov 50
run_vggt test_videos/PyneHall_1.mov 50
run_vggt test_videos/PyneHall_2.mov 50
run_vggt test_videos/Scully_1.mov 50
run_vggt test_videos/Scully_2.mov 50
run_vggt test_videos/Spelman_1.mov 50
run_vggt test_videos/Spelman_2.mov 50
run_vggt test_videos/SpelmanLaundry_1.mov 50
run_vggt test_videos/SpelmanLaundry_2.mov 50
run_vggt test_videos/SPIALounge_1.mov 50
run_vggt test_videos/SPIALounge_2.mov 50
run_vggt test_videos/WhitmanD101_1.mov 50
run_vggt test_videos/WhitmanD101_2.mov 50
run_vggt test_videos/WhitmanE115_1.mov 50
run_vggt test_videos/WhitmanE115_2.mov 50
