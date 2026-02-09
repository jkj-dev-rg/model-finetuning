# SigLIP2 Fine-Tuning

Fine-tune **google/siglip2-so400m-patch14-384** for image classification or image-text contrastive learning.

## Model

- **Model**: [google/siglip2-so400m-patch14-384](https://huggingface.co/google/siglip2-so400m-patch14-384)
- **Resolution**: 384×384 (patch size 14)
- **Parameters**: ~400M (SO400M)

## Setup

```bash
pip install -r requirements.txt
```

---

## AWS SageMaker + S3 (Image-Text Contrastive)

For **image-text contrastive fine-tuning** with data from S3 in SageMaker training jobs.

### Data structure (S3 or local)

```
15k-image-description/
├── train/
│   ├── images/
│   │   └── *.jpg
│   └── metadata.jsonl   # {"image_path": "images/foo.jpg", "query": "text description"}
├── val/
│   ├── images/
│   └── metadata.jsonl
└── test/
    ├── images/
    └── metadata.jsonl
```

Each line in `metadata.jsonl` is a JSON object with:
- `image_path`: path relative to split folder (e.g. `"images/123.jpg"`)
- `query`: text description/caption for the image

### SageMaker environment

SageMaker sets:
- `SM_CHANNEL_TRAINING` → data root (e.g. `/opt/ml/input/data/training`)
- `SM_MODEL_DIR` → model output (e.g. `/opt/ml/model`)

`config.py` uses these automatically when present.

### Passing arguments (Docker / SageMaker / hyperparameter tuning)

The container entrypoint runs `train_contrastive.py` and **forwards all arguments** to it. You can pass CLI args either as:

- **Docker**: `docker run ... image --epochs 5 --freeze-backbone`
- **SageMaker training job**: set **HyperParameters** in the job definition; SageMaker passes them as the container **CMD**. Map each hyperparameter to the script’s CLI flag (e.g. `epochs` → `--epochs`, `freeze_backbone` → `--freeze-backbone`).
- **SageMaker hyperparameter tuning**: define the same **HyperParameters** (and ranges for tuning). Each trial will get different values passed as `--epochs`, `--lr`, etc.

**Two ways to pass them:**

1. **Container CMD (arguments)**  
   Set the container’s command to the script args, e.g. `["--epochs", "5", "--freeze-backbone"]`. The entrypoint forwards all arguments to `train_contrastive.py`.

2. **SageMaker HyperParameters (env vars)**  
   In the training / tuning job, set **HyperParameters** (e.g. `epochs=5`, `freeze_backbone=true`). SageMaker sets `SM_HP_EPOCHS`, `SM_HP_FREEZE_BACKBONE`, etc. The entrypoint converts these to CLI args when no CMD is given.

**Example HyperParameters** (for tuning or single job):

| HyperParameter key | Becomes      | Example value / range   |
|--------------------|-------------|--------------------------|
| `epochs`           | `--epochs`  | `5` or `3,5,10`          |
| `batch_size`       | `--batch-size` | `16` or `8,16,32`   |
| `lr`               | `--lr`      | `2e-4` or `1e-4,2e-4,5e-4` |
| `freeze_backbone`  | `--freeze-backbone` | `true` (flag) or omit |
| `data_dir`         | `--data-dir` | (optional) |
| `output_dir`       | `--output-dir` | (optional) |

### Run contrastive training

```bash
# Local (data in ./data)
python train_contrastive.py --data-dir data --output-dir output/siglip2

# Projection-only: freeze vision/text backbones, train only projection layers (faster, less VRAM)
python train_contrastive.py --data-dir data --freeze-backbone

# SageMaker: entry point runs train_contrastive.py with DATA_DIR=SM_CHANNEL_TRAINING
```

---

## Image Classification

### 1. Hugging Face dataset (e.g. MNIST)

```bash
python train.py --dataset ylecun/mnist --epochs 3 --batch-size 16
```

### 2. Local folder (class subfolders)

```
data/
  train/
    class_0/
    class_1/
  val/
    class_0/
    class_1/
```

```bash
python train.py --dataset data --local
```

---

## Environment variables

| Variable | Default | Description |
|----------|---------|-------------|
| `SM_CHANNEL_TRAINING` | - | SageMaker training data path |
| `SM_MODEL_DIR` | - | SageMaker model output path |
| `DATA_DIR` | `data` | Data folder (`SM_CHANNEL_TRAINING` if set) |
| `OUTPUT_DIR` | `output/siglip2-finetuned` | Checkpoint output (`SM_MODEL_DIR` if set) |
| `NUM_EPOCHS` | `3` | Training epochs |
| `BATCH_SIZE` | `16` | Train batch size |
| `LEARNING_RATE` | `2e-4` | Learning rate |
| `USE_FP16` | `false` | Mixed precision |
| `FREEZE_BACKBONE` | `false` | If true, only train projection layers (vision/text heads + logit_scale/bias) |

## Docker & ECR

### Build and push to AWS ECR

**Linux/Mac (bash):**
```bash
chmod +x build_and_push.sh
./build_and_push.sh                    # defaults: us-east-1, siglip2-finetune, latest
./build_and_push.sh us-west-2 my-repo v1
```

**Windows (PowerShell):**
```powershell
.\build_and_push.ps1
.\build_and_push.ps1 -Region us-west-2 -Repository my-repo -Tag v1
```

Requires: Docker, AWS CLI configured with ECR permissions.

### S3 as filesystem (mount)

The image can mount an S3 location so training reads data as a filesystem. Set `S3_TRAINING_URI` to your bucket (and optional prefix):

```bash
# Example: s3://my-bucket/15k-image-description (must contain train/, val/, test/ with metadata.jsonl)
docker run --gpus all --device /dev/fuse --cap-add SYS_ADMIN \
  -e S3_TRAINING_URI=s3://my-bucket/15k-image-description \
  -e SM_MODEL_DIR=/opt/ml/model \
  -e AWS_ACCESS_KEY_ID=... \
  -e AWS_SECRET_ACCESS_KEY=... \
  siglip2-finetune
```

- **SageMaker**: You can set `S3_TRAINING_URI` in the job’s environment to mount S3 instead of using the default channel copy (container may need extra privileges for FUSE).
- **Local Docker**: Use `--device /dev/fuse --cap-add SYS_ADMIN` so s3fs can mount. Credentials via env vars or IAM.
- With a prefix, `DATA_DIR` is set to `DATA_MOUNT_PATH/prefix` so `train/`, `val/`, `test/` are found under it.

### Local Docker run (test, local data)

```bash
docker build -t siglip2-finetune .
docker run --gpus all -v /path/to/data:/opt/ml/input/data/training \
  -e SM_CHANNEL_TRAINING=/opt/ml/input/data/training \
  -e SM_MODEL_DIR=/opt/ml/model \
  siglip2-finetune
```

---

## Project structure

```
siglip2-finetune/
├── config.py            # Model and SageMaker paths
├── dataset_utils.py     # Datasets: HF, folders, metadata.jsonl
├── train.py             # Image classification
├── train_contrastive.py # Image-text contrastive (S3/SageMaker)
├── entrypoint.sh        # Optional S3 mount then run training
├── Dockerfile
├── build_and_push.sh    # Build & push to ECR (bash)
├── build_and_push.ps1   # Build & push to ECR (PowerShell)
├── requirements.txt
└── README.md
```

## References

- [SigLIP 2 paper](https://arxiv.org/abs/2502.14786)
- [Hugging Face SigLIP2 fine-tuning blog](https://huggingface.co/blog/prithivMLmods/siglip2-finetune-image-classification)
