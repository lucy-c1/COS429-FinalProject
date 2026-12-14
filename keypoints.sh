# run `chmod +x keypoints.sh` first
# run `./keypoints.sh`

find_keypoints(){
    scene=$1
    echo "${scene}"
    python find_keypoints.py "test_scenes/${scene}/output" --detectors sift corners --min_views 3
    echo -e "\n${scene} done\n"
}

find_keypoints Fine601_1
find_keypoints Fine601_2
find_keypoints Frist209_1
find_keypoints Frist209_2
find_keypoints McDonnell104_1
find_keypoints McDonnell104_2
find_keypoints PyneHall_1
find_keypoints PyneHall_2
find_keypoints Scully_1
find_keypoints Scully_2
find_keypoints Spelman_1
find_keypoints Spelman_2
find_keypoints SpelmanLaundry_1
find_keypoints SpelmanLaundry_2
find_keypoints SPIALounge_1
find_keypoints SPIALounge_2
find_keypoints WhitmanD101_1
find_keypoints WhitmanD101_2
find_keypoints WhitmanE115_1
find_keypoints WhitmanE115_2
