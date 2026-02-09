#!/bin/bash
# Entrypoint for SigLIP2 training (Docker / SageMaker).
# 1) Optional: mount S3 at DATA_MOUNT_PATH if S3_TRAINING_URI is set.
# 2) Run train_contrastive.py with any passed arguments (SageMaker hyperparameters).
#    All container CMD/args are forwarded, e.g. CMD ["--epochs", "5", "--freeze-backbone"].

set -e

DATA_MOUNT_PATH="${DATA_MOUNT_PATH:-/opt/ml/input/data/training}"

if [ -n "${S3_TRAINING_URI}" ]; then
    echo "Mounting S3 to ${DATA_MOUNT_PATH}: ${S3_TRAINING_URI}"
    mkdir -p "${DATA_MOUNT_PATH}"

    # s3fs: bucket or bucket/prefix -> mount point
    # Strip s3:// and use bucket as first component; prefix as path option if present
    if [[ "${S3_TRAINING_URI}" =~ ^s3://([^/]+)(.*)$ ]]; then
        BUCKET="${BASH_REMATCH[1]}"
        PREFIX="${BASH_REMATCH[2]#/}"  # leading slash removed
    else
        echo "Invalid S3_TRAINING_URI: ${S3_TRAINING_URI}"
        exit 1
    fi

    # s3fs mounts the whole bucket. If URI has a prefix (e.g. s3://bucket/15k-image-description),
    # point training at the subpath so train/val/test are found.
    s3fs "${BUCKET}" "${DATA_MOUNT_PATH}" -o use_cache=/tmp/s3fs -o allow_other

    if [ -n "${PREFIX}" ]; then
        export SM_CHANNEL_TRAINING="${DATA_MOUNT_PATH}/${PREFIX}"
        export DATA_DIR="${DATA_MOUNT_PATH}/${PREFIX}"
        echo "Data path (with prefix): ${DATA_DIR}"
    else
        export SM_CHANNEL_TRAINING="${DATA_MOUNT_PATH}"
        export DATA_DIR="${DATA_MOUNT_PATH}"
    fi

    echo "S3 mounted. Contents (bucket=${BUCKET}):"
    ls -la "${DATA_MOUNT_PATH}" || true
else
    echo "S3_TRAINING_URI not set; using existing data at ${DATA_MOUNT_PATH} (e.g. from SageMaker channel)."
fi

# Build training args: from CMD (docker run ... --epochs 5) and/or from SageMaker SM_HP_* env vars
SCRIPT="${SAGEMAKER_PROGRAM:-train_contrastive.py}"
TRAIN_ARGS=("$@")

# If no CMD args, build args from SM_HP_* (SageMaker hyperparameter tuning sets these)
if [ ${#TRAIN_ARGS[@]} -eq 0 ]; then
    for var in $(env | grep -E '^SM_HP_' | cut -d= -f1); do
        key="${var#SM_HP_}"
        key_lower="$(echo "$key" | tr '[:upper:]' '[:lower:]')"
        val="${!var}"
        # Map common hyperparameter names to CLI flags (epochs -> --epochs, freeze_backbone -> --freeze-backbone)
        case "$key_lower" in
            epochs)         TRAIN_ARGS+=(--epochs "$val") ;;
            batch_size)     TRAIN_ARGS+=(--batch-size "$val") ;;
            lr|learning_rate) TRAIN_ARGS+=(--lr "$val") ;;
            freeze_backbone) [ "$val" = "true" ] || [ "$val" = "1" ] && TRAIN_ARGS+=(--freeze-backbone) ;;
            data_dir)       TRAIN_ARGS+=(--data-dir "$val") ;;
            output_dir)     TRAIN_ARGS+=(--output-dir "$val") ;;
            *)              TRAIN_ARGS+=(--"$key_lower" "$val") ;;
        esac
    done
fi

echo "Running: python -u ${SCRIPT} ${TRAIN_ARGS[*]}"
exec python -u "${SCRIPT}" "${TRAIN_ARGS[@]}"
