#!/usr/bin/env python3
"""
Run SigLIP2 contrastive fine-tuning locally (no SageMaker).

Usage:
  python run_local.py
  python run_local.py --data-dir ./data --output-dir ./output --epochs 2 --batch-size 8
  python run_local.py --create-sample-data   # create minimal sample data then train

Data layout (same as SageMaker):
  <data-dir>/
    train/
      images/
        *.jpg
      metadata.jsonl   # {"image_path": "images/foo.jpg", "query": "description"}
    val/
      images/
      metadata.jsonl

Default local data dir: C:\\Users\\jyoth\\Downloads\\colpali python\\finetune-data-gen\\15k-image-description
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

# Default data dir for local runs (15k-image-description folder)
DEFAULT_DATA_DIR = r"C:\Users\jyoth\Downloads\colpali python\finetune-data-gen\15k-image-description"


def create_sample_data(data_dir: str, num_train: int = 20, num_val: int = 6) -> None:
    """Create minimal sample data for local testing (no real images; you must add images or use real data)."""
    data_path = Path(data_dir)
    train_img = data_path / "train" / "images"
    val_img = data_path / "val" / "images"
    train_img.mkdir(parents=True, exist_ok=True)
    val_img.mkdir(parents=True, exist_ok=True)

    # Create placeholder metadata; user should replace with real images or use their own data
    train_meta = data_path / "train" / "metadata.jsonl"
    val_meta = data_path / "val" / "metadata.jsonl"

    def write_meta(path: Path, count: int, prefix: str):
        with open(path, "w", encoding="utf-8") as f:
            for i in range(count):
                img_name = f"img_{i:04d}.jpg"
                f.write(json.dumps({"image_path": f"images/{img_name}", "query": f"{prefix} image {i}"}) + "\n")

    write_meta(train_meta, num_train, "train")
    write_meta(val_meta, num_val, "val")

    # Create tiny placeholder images so the dataset loader doesn't fail (PIL 1x1 pixel)
    try:
        jpeg_bytes = _minimal_jpeg_bytes()
        for i in range(num_train):
            (train_img / f"img_{i:04d}.jpg").write_bytes(jpeg_bytes)
        for i in range(num_val):
            (val_img / f"img_{i:04d}.jpg").write_bytes(jpeg_bytes)
        print(f"[run_local] Created {num_train} train + {num_val} val placeholder images and metadata under {data_dir}")
    except Exception as e:
        print(f"[run_local] Wrote metadata only. Add real JPGs to {train_img} and {val_img} (or copy your own data). Error: {e}")


def _minimal_jpeg_bytes() -> bytes:
    """Return minimal valid JPEG (1x1 pixel) for placeholder data."""
    try:
        from PIL import Image
        import io
        im = Image.new("RGB", (1, 1), color=(128, 128, 128))
        buf = io.BytesIO()
        im.save(buf, format="JPEG", quality=85)
        return buf.getvalue()
    except Exception:
        return b""


def main():
    parser = argparse.ArgumentParser(description="Run SigLIP2 fine-tuning locally")
    parser.add_argument("--data-dir", default=DEFAULT_DATA_DIR, help="Local data root (train/, val/ with metadata.jsonl)")
    parser.add_argument("--output-dir", default="output/siglip2-finetuned", help="Where to save checkpoints")
    parser.add_argument("--epochs", type=int, default=2, help="Number of epochs (small for local test)")
    parser.add_argument("--batch-size", type=int, default=4, help="Batch size (smaller for local GPU/CPU)")
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--freeze-backbone", action="store_true", default=True, help="Freeze backbone (default True)")
    parser.add_argument("--no-freeze-backbone", action="store_false", dest="freeze_backbone")
    parser.add_argument(
        "--create-sample-data",
        action="store_true",
        help="Create minimal sample data under --data-dir then run training",
    )
    parser.add_argument("--dry-run", action="store_true", help="Only print the command, do not run")
    args = parser.parse_args()

    if args.create_sample_data:
        create_sample_data(args.data_dir)

    data_dir = os.path.abspath(args.data_dir)
    output_dir = os.path.abspath(args.output_dir)
    train_meta = Path(data_dir) / "train" / "metadata.jsonl"
    if not train_meta.exists():
        print(f"ERROR: No train metadata at {train_meta}. Use --create-sample-data or point --data-dir to your data.", file=sys.stderr)
        sys.exit(1)

    cmd = [
        sys.executable,
        "train_contrastive.py",
        "--data-dir", data_dir,
        "--output-dir", output_dir,
        "--epochs", str(args.epochs),
        "--batch-size", str(args.batch_size),
        "--lr", str(args.lr),
        "--freeze-backbone", "True" if args.freeze_backbone else "False",
    ]
    print("[run_local] Running:", " ".join(cmd))
    if args.dry_run:
        return
    rc = subprocess.call(cmd, cwd=os.path.dirname(os.path.abspath(__file__)))
    sys.exit(rc)


if __name__ == "__main__":
    main()
