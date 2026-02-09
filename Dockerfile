# SigLIP2 fine-tuning for SageMaker
# GPU image with PyTorch + CUDA; optional S3 mount via s3fs
FROM pytorch/pytorch:2.1.0-cuda11.8-cudnn8-runtime

ENV DEBIAN_FRONTEND=noninteractive
ENV TZ=UTC
RUN apt-get update && apt-get install -y \
    git \
    build-essential \
    s3fs \
    fuse \
    awscli \
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt \
    && rm /tmp/requirements.txt

# SageMaker training toolkit (for SM_CHANNEL_*, SM_MODEL_DIR, etc.)
RUN pip install --no-cache-dir sagemaker-training

# Copy training code
COPY config.py dataset_utils.py train_contrastive.py train.py /opt/ml/code/

# SageMaker will run SAGEMAKER_PROGRAM via sagemaker-training (no custom entrypoint)
ENV SAGEMAKER_PROGRAM=train_contrastive.py
ENV PYTHONUNBUFFERED=1

WORKDIR /opt/ml/code
