ARG PYTORCH="2.7.0"
ARG CUDA="12.8"
ARG CUDNN="9"

FROM pytorch/pytorch:${PYTORCH}-cuda${CUDA}-cudnn${CUDNN}-devel

ENV TORCH_CUDA_ARCH_LIST="7.0 7.5 8.0 8.6 8.9 9.0 12.0+PTX" \
    TORCH_NVCC_FLAGS="-Xfatbin -compress-all" \
    FORCE_CUDA="1" \
    DEBIAN_FRONTEND=noninteractive

ENV PATH=/usr/local/cuda/bin:$PATH

RUN apt-get update \
    && apt-get install -y ffmpeg libsm6 libxext6 git ninja-build libglib2.0-0 libxrender-dev \
    && apt-get clean \
    && rm -rf /var/lib/apt/lists/*

# MMEngine, MMCV and MMDetection
RUN pip install openmim && \
    mim install "mmengine==0.10.7" "mmcv==2.1.0" "mmdet==3.2.0"

# MMDetection3D v1.4.0 (this repository only adds projects on top of it)
RUN git clone https://github.com/open-mmlab/mmdetection3d.git -b v1.4.0 --depth 1 /opt/mmdetection3d \
    && cd /opt/mmdetection3d \
    && pip install --no-cache-dir -e .

RUN pip install --no-cache-dir numpy==1.26.4 scikit-learn==1.6.1 einops normflows
RUN pip install --no-cache-dir flash-attn --no-build-isolation
# Sparse convolutions / voxelization for SECONDETR (same version as used for the paper results)
RUN pip install --no-cache-dir spconv-cu126==2.3.8
# Upstream fix after v1.4.0 (open-mmlab/mmdetection3d#2872): np.long does not exist in numpy 1.24+ (used by GT sampling in SECONDETR training)
RUN sed -i 's/dtype=np.long)/dtype=np.int64)/' /opt/mmdetection3d/mmdet3d/datasets/transforms/dbsampler.py \
    && ! grep -q 'np\.long' /opt/mmdetection3d/mmdet3d/datasets/transforms/dbsampler.py

# The repository is mounted at /query2uncertainty (see run.sh); "projects.PETR.petr" and "projects.SECONDETR.secondetr" are imported from there.
# Checkpoints / density models contain pickled Python objects: allow full torch.load (torch >= 2.6).
ENV PYTHONPATH=/query2uncertainty \
    TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

WORKDIR /query2uncertainty
