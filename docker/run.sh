#!/bin/bash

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


function run_base() {
    # docker run -itd --net host --ipc=host -v /home/hanfeng/Workspace/trdg:/workspace  --workdir /workspace --name trdg_base ubuntu:22.04
    docker commit trdg_base trdg:py3.10-0.1
}

function run_docker2() {
    image=trdg:py3.10-0.1
    container_name="trdg_dev1"
    mount_params="-v /home/hanfeng/Workspace/trdg:/workspace \
        -v /opt/datasets/data-forge-resource:/public/data-forge-resource \
        -v /opt/datasets/synth_data:/public/synth_data \
        -v /opt/datasets/yuliao:/public/yuliao"

    docker run -itd --net host --ipc=host --workdir /workspace --name $container_name $mount_params $image
}

# run_base
# run_docker
run_docker2