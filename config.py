"""
Configuration for SigLIP2 fine-tuning.
Model: google/siglip2-so400m-patch14-384

AWS SageMaker: data is at SM_CHANNEL_TRAINING, model output to SM_MODEL_DIR.
"""

import os

# --- Model ---
MODEL_NAME = "google/siglip2-so400m-patch14-384"

# --- Paths ---
# SageMaker: SM_CHANNEL_TRAINING = /opt/ml/input/data/training (default)
#           SM_MODEL_DIR = /opt/ml/model
OUTPUT_DIR = os.environ.get("SM_MODEL_DIR", os.environ.get("OUTPUT_DIR", "output/siglip2-finetuned"))
DATA_DIR = os.environ.get("SM_CHANNEL_TRAINING", os.environ.get("DATA_DIR", "data"))
LOGS_DIR = os.environ.get("LOGS_DIR", "logs")

# --- Dataset ---
# Use Hugging Face dataset ID or path to local folder
# Example: "ylecun/mnist" or path to folder with train/val subdirs
DATASET_NAME = os.environ.get("DATASET_NAME", "ylecun/mnist")
DATASET_CONFIG = os.environ.get("DATASET_CONFIG", None)  # e.g. "mnist" for some datasets

# --- Training ---
NUM_EPOCHS = int(os.environ.get("NUM_EPOCHS", "3"))
BATCH_SIZE = int(os.environ.get("BATCH_SIZE", "16"))
EVAL_BATCH_SIZE = int(os.environ.get("EVAL_BATCH_SIZE", "8"))
LEARNING_RATE = float(os.environ.get("LEARNING_RATE", "2e-4"))
WEIGHT_DECAY = float(os.environ.get("WEIGHT_DECAY", "0.02"))
WARMUP_STEPS = int(os.environ.get("WARMUP_STEPS", "50"))
SAVE_TOTAL_LIMIT = int(os.environ.get("SAVE_TOTAL_LIMIT", "4"))

# --- Device ---
USE_FP16 = os.environ.get("USE_FP16", "false").lower() == "true"

# --- Projection-only training ---
# When True, freeze vision and text backbones and only train projection layers (heads + logit_scale/bias)
FREEZE_BACKBONE = os.environ.get("FREEZE_BACKBONE", "false").lower() == "true"
