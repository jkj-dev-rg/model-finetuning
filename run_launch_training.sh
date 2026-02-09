#!/usr/bin/env bash
# Run launch_training.py using the SAME Python that we install deps into
# (avoids wrong-env issues, similar to clip-training-job/run_launch_training.sh).

set -e

cd "$(dirname "$0")"
echo "Using Python: $(python -c 'import sys; print(sys.executable)')"

# Install local dependencies (includes boto3 + sagemaker for the launcher)
python -m pip install -r requirements.txt -q

exec python launch_training.py "$@"

