"""
Fine-tune SigLIP2 (google/siglip2-so400m-patch14-384) for image-text contrastive learning.

Designed for AWS SageMaker fine-tuning jobs with data from S3:

    15k-image-description/
    ├── train/
    │   ├── images/
    │   │   └── *.jpg
    │   └── metadata.jsonl   <- {"image_path": "images/foo.jpg", "query": "text"}
    ├── val/
    │   ├── images/
    │   └── metadata.jsonl
    └── test/
        ├── images/
        └── metadata.jsonl
"""

import argparse
import os
import sys

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import (
    AutoImageProcessor,
    AutoModel,
    AutoProcessor,
    PreTrainedTokenizerFast,
    get_scheduler,
)

from config import (
    BATCH_SIZE,
    DATA_DIR,
    EVAL_BATCH_SIZE,
    FREEZE_BACKBONE as CONFIG_FREEZE_BACKBONE,
    LEARNING_RATE,
    MODEL_NAME,
    NUM_EPOCHS,
    OUTPUT_DIR,
    SAVE_TOTAL_LIMIT,
    USE_FP16,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from dataset_utils import load_metadata_jsonl_dataset


def freeze_backbone_unfreeze_projection(model):
    """
    Freeze vision and text encoding backbones; train only projection layers.
    Trainable: vision head (pooling/projection), text head (linear to projection_size), logit_scale, logit_bias.
    """
    # Freeze all parameters first
    for param in model.parameters():
        param.requires_grad = False

    # Unfreeze projection-related parameters (heads + logit scale/bias)
    trainable = []
    for name, param in model.named_parameters():
        if "head" in name or "logit_scale" in name or "logit_bias" in name:
            param.requires_grad = True
            trainable.append(name)

    total = sum(p.numel() for p in model.parameters())
    trainable_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"[SigLIP2] Frozen backbone; training projection layers only: {trainable_count:,} / {total:,} parameters")
    return trainable


def collate_fn_contrastive(batch, processor):
    """Collate batch: images + text -> processor -> model inputs."""
    images = [item["image"] for item in batch]
    texts = [item["query"] for item in batch]
    # SigLIP2: padding="max_length", max_length=64
    inputs = processor(
        text=texts,
        images=images,
        return_tensors="pt",
        padding="max_length",
        max_length=64,
        truncation=True,
    )
    return inputs


def load_processor_robust(model_name: str):
    """
    Load SigLIP2 processor. AutoProcessor can fail with vocab_file None (HF tokenizer config issue).
    Fallback: load image processor + tokenizer (PreTrainedTokenizerFast from tokenizer.json) and build processor.
    """
    try:
        return AutoProcessor.from_pretrained(model_name)
    except (TypeError, OSError) as e:
        if "NoneType" in str(e) or "vocab_file" in str(e).lower():
            pass
        else:
            raise
    # Fallback: load components separately (avoids broken SiglipTokenizer config on hub)
    from transformers import Siglip2Processor

    image_processor = AutoImageProcessor.from_pretrained(model_name)
    # tokenizer.json works with PreTrainedTokenizerFast; avoids SentencePiece vocab_file issue
    tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
    return Siglip2Processor(image_processor=image_processor, tokenizer=tokenizer)


def str2bool(v: str) -> bool:
    """Parse boolean arguments from strings (true/false/1/0)."""
    if isinstance(v, bool):
        return v
    v_lower = v.lower()
    if v_lower in {"true", "1", "yes", "y"}:
        return True
    if v_lower in {"false", "0", "no", "n"}:
        return False
    raise argparse.ArgumentTypeError(f"Boolean value expected, got '{v}'")


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SigLIP2 for image-text contrastive learning")
    parser.add_argument("--data-dir", default=DATA_DIR, help="Data root (train/, val/, test/ with metadata.jsonl)")
    parser.add_argument("--output-dir", default=OUTPUT_DIR)
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    # Accept both CLI styles: --batch-size (manual) and --batch_size (SageMaker HyperParameters)
    parser.add_argument(
        "--batch-size",
        "--batch_size",
        dest="batch_size",
        type=int,
        default=BATCH_SIZE,
    )
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    # Accept both --freeze-backbone (flag) and --freeze_backbone True/False (from SageMaker)
    parser.add_argument(
        "--freeze-backbone",
        "--freeze_backbone",
        dest="freeze_backbone",
        type=str2bool,
        nargs="?",
        const=True,
        default=CONFIG_FREEZE_BACKBONE,
        help="Freeze vision and text encoders; only train projection layers (heads + logit_scale/bias)",
    )
    args = parser.parse_args()

    print(f"[SigLIP2] Loading model and processor: {MODEL_NAME}")
    processor = load_processor_robust(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME)

    if args.freeze_backbone:
        freeze_backbone_unfreeze_projection(model)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    print(f"[SigLIP2] Loading data from {args.data_dir}")
    splits = load_metadata_jsonl_dataset(args.data_dir)
    if "train" not in splits:
        print("ERROR: No train split found. Expected train/metadata.jsonl.", file=sys.stderr)
        sys.exit(1)

    train_ds = splits["train"]
    val_ds = splits.get("val")
    test_ds = splits.get("test")

    # Dataset: image_path (Image) -> PIL when indexed, query -> str
    train_ds.set_format(type=None, columns=["image_path", "query"])
    # When we iterate, image_path is already loaded as PIL by Image() feature
    # So we need to pass the right key - the dataset has "image_path" column cast to Image
    # which yields PIL when accessed. And "query" is the text.
    # For set_transform we'd need to return image and query. The columns are image_path, query.
    def collate_wrapper(batch):
        # batch is list of dicts with image_path (PIL) and query (str)
        items = [{"image": b["image_path"], "query": b["query"]} for b in batch]
        return collate_fn_contrastive(items, processor)

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,  # SageMaker: avoid multiprocessing issues
        collate_fn=collate_wrapper,
    )
    val_loader = None
    if val_ds:
        val_ds.set_format(type=None, columns=["image_path", "query"])
        val_loader = DataLoader(
            val_ds,
            batch_size=EVAL_BATCH_SIZE,
            shuffle=False,
            num_workers=0,
            collate_fn=collate_wrapper,
        )

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=WEIGHT_DECAY)
    num_training_steps = len(train_loader) * args.epochs
    lr_scheduler = get_scheduler(
        "linear",
        optimizer=optimizer,
        num_warmup_steps=WARMUP_STEPS,
        num_training_steps=num_training_steps,
    )

    scaler = torch.GradScaler() if USE_FP16 else None

    os.makedirs(args.output_dir, exist_ok=True)
    best_val_loss = float("inf")
    checkpoints_saved = []

    for epoch in range(args.epochs):
        model.train()
        total_loss = 0.0
        pbar = tqdm(train_loader, desc=f"Epoch {epoch + 1}/{args.epochs}")

        for batch in pbar:
            inputs = {k: v.to(device) for k, v in batch.items()}
            optimizer.zero_grad()

            if USE_FP16:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    outputs = model(**inputs, return_loss=True)
                    loss = outputs.loss
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                outputs = model(**inputs, return_loss=True)
                loss = outputs.loss
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()

            lr_scheduler.step()
            total_loss += loss.item()
            pbar.set_postfix(loss=loss.item())

        avg_train_loss = total_loss / len(train_loader)
        print(f"[SigLIP2] Epoch {epoch + 1} train loss: {avg_train_loss:.4f}")

        if val_loader:
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for batch in tqdm(val_loader, desc="Validation"):
                    inputs = {k: v.to(device) for k, v in batch.items()}
                    outputs = model(**inputs, return_loss=True)
                    val_loss += outputs.loss.item()
            avg_val_loss = val_loss / len(val_loader)
            print(f"[SigLIP2] Epoch {epoch + 1} val loss: {avg_val_loss:.4f}")

            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                ckpt_path = os.path.join(args.output_dir, "best")
                model.save_pretrained(ckpt_path)
                processor.save_pretrained(ckpt_path)
                print(f"[SigLIP2] Saved best checkpoint to {ckpt_path}")

        # Save epoch checkpoint
        ckpt_path = os.path.join(args.output_dir, f"epoch-{epoch + 1}")
        model.save_pretrained(ckpt_path)
        processor.save_pretrained(ckpt_path)
        checkpoints_saved.append(ckpt_path)

        # Prune old epoch checkpoints (keep best + last N)
        import shutil
        epoch_ckpts = [c for c in checkpoints_saved if "best" not in c]
        if len(epoch_ckpts) > SAVE_TOTAL_LIMIT:
            for old in epoch_ckpts[:-SAVE_TOTAL_LIMIT]:
                if os.path.isdir(old):
                    shutil.rmtree(old, ignore_errors=True)

    # Final save to output dir (SageMaker expects model in SM_MODEL_DIR)
    model.save_pretrained(args.output_dir)
    processor.save_pretrained(args.output_dir)
    print(f"[SigLIP2] Training complete. Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
