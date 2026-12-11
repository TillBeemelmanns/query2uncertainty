#!/usr/bin/env bash
# Start the container "query2uncertainty" in the background.
#
# Usage: bash docker/run.sh <nuscenes_dir> <work_dir>
#   nuscenes_dir  nuScenes root (v1.0-trainval, samples, sweeps, maps, *.pkl info files)
#   work_dir      checkpoints and outputs (created if missing)
#
# Mounts: repository -> /query2uncertainty
#         nuscenes_dir -> /query2uncertainty/data/nuscenes
#         work_dir     -> /query2uncertainty/work_dirs
# Attach with: docker exec -it query2uncertainty bash
set -e
if [ $# -ne 2 ]; then
    echo "Usage: bash docker/run.sh <nuscenes_dir> <work_dir>"; exit 1
fi
REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NUSCENES_DIR="$(realpath "$1")"
mkdir -p "$2"
WORK_DIR="$(realpath "$2")"

docker run \
--name query2uncertainty \
--gpus all \
--shm-size=32g \
--rm \
-it \
-d \
--mount type=bind,source="${REPO_DIR}",target=/query2uncertainty \
--mount type=bind,source="${NUSCENES_DIR}",target=/query2uncertainty/data/nuscenes \
--mount type=bind,source="${WORK_DIR}",target=/query2uncertainty/work_dirs \
query2uncertainty
