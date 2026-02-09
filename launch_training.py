#!/usr/bin/env python3
"""
Launch a SageMaker training job for SigLIP2 contrastive fine-tuning.

This is the SigLIP2 equivalent of the CLIP project's launch script:
- You run it locally (from your laptop / dev box)
- It constructs a SageMaker Estimator that points at your ECR image
- It wires in S3 data channels and hyperparameters
- It calls SageMaker's CreateTrainingJob under the hood via the SDK
"""

import argparse
from datetime import datetime

import boto3
import sagemaker
from sagemaker.estimator import Estimator


def parse_args():
    parser = argparse.ArgumentParser(
        description="Launch SigLIP2 contrastive fine-tuning on SageMaker"
    )
    parser.add_argument(
        "--bucket",
        required=True,
        help="S3 bucket name for data and outputs (e.g. my-bucket)",
    )
    parser.add_argument(
        "--prefix",
        default="",
        help="S3 prefix/folder containing train/val/test folders "
        "(e.g. 15k-image-description). Optional.",
    )
    parser.add_argument(
        "--role",
        help="SageMaker execution role ARN (optional, will auto-detect if not provided)",
    )
    parser.add_argument(
        "--instance-type",
        default="ml.p3.2xlarge",
        help="Training instance type (e.g. ml.p3.2xlarge, ml.g5.2xlarge)",
    )
    parser.add_argument(
        "--instance-count",
        type=int,
        default=1,
        help="Number of instances",
    )
    parser.add_argument(
        "--distributed",
        action="store_true",
        help="Reserved flag for future distributed training (currently unused).",
    )
    parser.add_argument(
        "--use-spot-instances",
        action="store_true",
        help="Use Spot instances (cheaper, can be interrupted)",
    )
    parser.add_argument(
        "--max-wait",
        type=int,
        default=86400,
        help="Max wait time for Spot in seconds (default: 86400 = 24h). "
        "Only used with --use-spot-instances.",
    )

    # ECR image settings (so you can match an existing repo/tag)
    parser.add_argument(
        "--repository-name",
        default="siglip2-finetune",
        help="ECR repository name (default: siglip2-finetune)",
    )
    parser.add_argument(
        "--image-tag",
        default="latest",
        help="ECR image tag (default: latest)",
    )

    # Training hyperparameters (forwarded as SageMaker HyperParameters)
    parser.add_argument(
        "--epochs",
        type=int,
        default=3,
        help="Number of training epochs (default: 3)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=16,
        help="Training batch size (default: 16)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate (default: 2e-4)",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Freeze vision/text backbones and train only projection layers",
    )

    parser.add_argument(
        "--region",
        default="us-east-1",
        help="AWS region (default: us-east-1)",
    )
    return parser.parse_args()


def get_execution_role(region: str) -> str:
    """Get SageMaker execution role, trying local detection first."""
    try:
        # If running inside a SageMaker environment, this works directly
        role = sagemaker.get_execution_role()
        return role
    except Exception:
        pass

    # Fallback: search IAM roles for a SageMaker execution role
    iam = boto3.client("iam", region_name=region)
    try:
        paginator = iam.get_paginator("list_roles")
        for page in paginator.paginate():
            for role in page.get("Roles", []):
                if "SageMaker" in role.get("RoleName", ""):
                    return role["Arn"]
    except Exception:
        pass

    raise ValueError(
        "Could not find SageMaker execution role. Please:\n"
        "1. Create a SageMaker execution role in the IAM console, OR\n"
        "2. Provide role ARN using --role argument"
    )


def main():
    args = parse_args()

    print("=" * 60)
    print("SigLIP2 Contrastive Fine-tuning - SageMaker Training Job")
    print("=" * 60)

    # Get AWS account ID
    sts = boto3.client("sts", region_name=args.region)
    account_id = sts.get_caller_identity()["Account"]

    # Get execution role
    if args.role:
        role = args.role
    else:
        print("\nAttempting to auto-detect SageMaker execution role...")
        role = get_execution_role(args.region)

    print(f"\nConfiguration:")
    print(f"  AWS Account: {account_id}")
    print(f"  Region: {args.region}")
    print(f"  Role: {role}")
    print(f"  S3 Bucket: {args.bucket}")
    print(f"  S3 Prefix: {args.prefix or '(none)'}")
    print(f"  Instance Type: {args.instance_type}")
    print(f"  Instance Count: {args.instance_count}")
    print(f"  Use Spot Instances: {args.use_spot_instances}")
    if args.use_spot_instances:
        print(f"  Max Wait (Spot): {args.max_wait}s ({args.max_wait // 3600}h)")

    # Construct image URI (must match your ECR repo/tag)
    repository_name = args.repository_name
    image_tag = args.image_tag
    image_uri = (
        f"{account_id}.dkr.ecr.{args.region}.amazonaws.com/"
        f"{repository_name}:{image_tag}"
    )

    print(f"\nImage URI: {image_uri}")

    # Verify image exists in ECR
    ecr = boto3.client("ecr", region_name=args.region)
    try:
        ecr.describe_images(
            repositoryName=repository_name,
            imageIds=[{"imageTag": image_tag}],
        )
        print("✓ Docker image found in ECR")
    except Exception:
        print("\n✗ ERROR: Docker image not found in ECR!")
        print("Please run './build_and_push.sh' first to build and push the image.")
        return

    # Verify S3 bucket (and optionally basic train/ structure)
    s3 = boto3.client("s3", region_name=args.region)
    data_prefix = args.prefix.rstrip("/") + "/" if args.prefix else ""

    try:
        s3.head_bucket(Bucket=args.bucket)
        print(f"✓ S3 bucket '{args.bucket}' exists")

        # Check for train folder structure
        train_prefix = f"{data_prefix}train/"
        response = s3.list_objects_v2(
            Bucket=args.bucket,
            Prefix=train_prefix,
            MaxKeys=1,
        )
        if "Contents" in response:
            print(f"✓ Training data found at s3://{args.bucket}/{train_prefix}")
        else:
            print(f"⚠ WARNING: No data found at s3://{args.bucket}/{train_prefix}")
            print(
                "Expected structure: bucket/<prefix>/train/images/ "
                "and train/metadata.jsonl"
            )
            print("Make sure to upload your dataset before training!")
    except Exception:
        print(f"✗ ERROR: S3 bucket '{args.bucket}' not found or not accessible")
        return

    # Hyperparameters passed to the container as SageMaker HyperParameters.
    # entrypoint.sh maps these to CLI flags for train_contrastive.py.
    hyperparameters = {
        "epochs": str(args.epochs),
        "batch_size": str(args.batch_size),
        "lr": str(args.learning_rate),
    }
    if args.freeze_backbone:
        hyperparameters["freeze_backbone"] = "true"

    print("\nHyperparameters:")
    for key, value in hyperparameters.items():
        print(f"  {key}: {value}")

    # Create SageMaker Estimator (optionally using Spot instances)
    estimator_kw = dict(
        image_uri=image_uri,
        role=role,
        instance_count=args.instance_count,
        instance_type=args.instance_type,
        output_path=f"s3://{args.bucket}/output/",
        hyperparameters=hyperparameters,
        base_job_name="siglip2-finetune",
    )
    if args.use_spot_instances:
        estimator_kw["use_spot_instances"] = True
        estimator_kw["max_wait"] = args.max_wait

    estimator = Estimator(**estimator_kw)

    # Data channels: SageMaker copies S3 data into /opt/ml/input/data/training
    s3_data_path = (
        f"s3://{args.bucket}/{data_prefix}"
        if data_prefix
        else f"s3://{args.bucket}/"
    )
    data_channels = {
        "training": s3_data_path,
    }

    # Generate job name
    timestamp = datetime.now().strftime("%Y-%m-%d-%H-%M-%S")
    job_name = f"siglip2-finetune-{timestamp}"

    print(f"\n{'=' * 60}")
    print(f"Launching training job: {job_name}")
    print(f"{'=' * 60}")
    print("\nThis will:")
    print(
        f"  1. Provision {args.instance_count}x {args.instance_type} instance(s)"
        + (" (Spot)" if args.use_spot_instances else "")
    )
    print(f"  2. Download data from {s3_data_path}")
    print(f"  3. Run training for {args.epochs} epochs")
    print(f"  4. Save model to s3://{args.bucket}/output/")
    print("  5. Shut down instances automatically")
    print("\nMonitor at:")
    print(
        f"  https://{args.region}.console.aws.amazon.com/sagemaker/home"
        f"?region={args.region}#/jobs/{job_name}"
    )

    # Ask for confirmation
    response = input("\nProceed? (yes/no): ")
    if response.lower() not in ["yes", "y"]:
        print("Training cancelled.")
        return

    # Launch training
    print("\nLaunching training job...")
    try:
        estimator.fit(
            inputs=data_channels,
            job_name=job_name,
            wait=False,  # Don't block - job runs in background
        )

        print(f"\n{'=' * 60}")
        print("✓ TRAINING JOB LAUNCHED SUCCESSFULLY!")
        print(f"{'=' * 60}")
        print(f"\nJob Name: {job_name}")
        print("Status: Training started")
        print("\nTo monitor:")
        print(
            f"  • AWS Console: https://{args.region}.console.aws.amazon.com/"
            f"sagemaker/home?region={args.region}#/jobs/{job_name}"
        )
        print("  • CloudWatch Logs: /aws/sagemaker/TrainingJobs")
        print("\nOnce complete, model will be at:")
        print(
            f"  s3://{args.bucket}/output/{job_name}/output/model.tar.gz"
        )
        print("\nTo download model:")
        print(
            "  aws s3 cp "
            f"s3://{args.bucket}/output/{job_name}/output/model.tar.gz ./"
        )
        print()

    except Exception as e:
        print("\n✗ ERROR launching training job:")
        print(f"  {str(e)}")


if __name__ == "__main__":
    main()

