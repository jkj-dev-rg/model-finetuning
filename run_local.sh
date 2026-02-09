#!/usr/bin/env bash
# Run SigLIP2 fine-tuning locally.
# First time: use --create-sample-data to create minimal data under data/
#   python run_local.py --create-sample-data
# Then: python run_local.py
# Or use your own data: python run_local.py --data-dir /path/to/data --output-dir /path/to/output

set -e
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
cd "$SCRIPT_DIR"
exec python run_local.py "$@"
