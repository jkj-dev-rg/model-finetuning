#!/bin/bash

# Build SigLIP2 fine-tuning Docker image and push to AWS ECR
# Usage:
#   ./build_and_push.sh                 # defaults: us-east-1, model-finetuning, siglip2
#   ./build_and_push.sh us-east-1 my-repo my-tag

set -e

REGION="${1:-us-east-1}"
REPOSITORY_NAME="${2:-model-finetuning}"
MODEL_NAME="${3:-siglip2}"

# Get AWS account ID automatically
ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text 2>/dev/null || true)

if [ -z "$ACCOUNT_ID" ]; then
    echo "Error: Could not get AWS account ID. Make sure AWS CLI is configured (aws configure)." >&2
    exit 1
fi

FULLNAME="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com/${REPOSITORY_NAME}:${MODEL_NAME}"

echo "======================================="
echo "SigLIP2 Fine-Tuning - Build & Push"
echo "======================================="
echo "Account ID:   $ACCOUNT_ID"
echo "Region:       $REGION"
echo "Repository:   $REPOSITORY_NAME"
echo "Model/Tag:    $MODEL_NAME"
echo "Image:        $FULLNAME"
echo "======================================="

# Create ECR repository if it doesn't exist
echo ""
echo "Step 1: Creating ECR repository (if needed)..."
if ! aws ecr describe-repositories --repository-names "${REPOSITORY_NAME}" --region "${REGION}" >/dev/null 2>&1; then
    aws ecr create-repository --repository-name "${REPOSITORY_NAME}" --region "${REGION}" >/dev/null
fi
echo "  Done"

# Login to ECR (get password first to avoid pipe hang on Windows/Git Bash)
echo ""
echo "Step 2: Logging in to ECR..."
ECR_REGISTRY="${ACCOUNT_ID}.dkr.ecr.${REGION}.amazonaws.com"
ECR_PASS=$(aws ecr get-login-password --region "${REGION}")
echo "${ECR_PASS}" | docker login --username AWS --password-stdin "${ECR_REGISTRY}"
echo "  Done"

# Build Docker image
echo ""
echo "Step 3: Building Docker image..."
echo "This may take 10–15 minutes on first build..."
docker build -t "${REPOSITORY_NAME}:${MODEL_NAME}" .
echo "  Done"

# Tag image
echo ""
echo "Step 4: Tagging image..."
docker tag "${REPOSITORY_NAME}:${MODEL_NAME}" "${FULLNAME}"
echo "  Done"

# Push to ECR
echo ""
echo "Step 5: Pushing image to ECR..."
docker push "${FULLNAME}"
echo "  Done"

echo ""
echo "======================================="
echo "SUCCESS"
echo "======================================="
echo "Image URI: ${FULLNAME}"
echo ""
echo "Use this URI for SageMaker training jobs."
echo ""
