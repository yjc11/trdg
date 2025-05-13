function run_docker() {
    image=be529ebc3048
    container_name="text_generation"
    mount_params="-v /home/hanfeng:/home/hanfeng \
                -v /nfs_data:/nfs_data \
                -v /home/public:/home/public \
                -v /nfs_106_2/alg/data-forge-resource:/public/data-forge-resource "
    workdir="/home/hanfeng/workspace/TextRecognitionDataGenerator"
    docker run -itd --gpus all --net host --ipc=host --workdir $workdir --name $container_name $mount_params $image
}
run_docker