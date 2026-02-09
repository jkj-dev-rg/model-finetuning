"""
Dataset loading and preprocessing for SigLIP2 fine-tuning.
Supports Hugging Face datasets, custom image folders, and S3/SageMaker metadata.jsonl format.
"""

import json
import os
from pathlib import Path

from datasets import Dataset, Image, ClassLabel, load_dataset
from torchvision.transforms import (
    Compose,
    Normalize,
    RandomAdjustSharpness,
    RandomHorizontalFlip,
    RandomResizedCrop,
    RandomRotation,
    Resize,
    ToTensor,
)


def get_processor_config(model_name: str):
    """Load processor and extract image preprocessing params."""
    from transformers import AutoImageProcessor, AutoProcessor, PreTrainedTokenizerFast, Siglip2Processor

    try:
        processor = AutoProcessor.from_pretrained(model_name)
    except (TypeError, OSError) as e:
        if "NoneType" in str(e) or "vocab_file" in str(e).lower():
            image_processor = AutoImageProcessor.from_pretrained(model_name)
            tokenizer = PreTrainedTokenizerFast.from_pretrained(model_name)
            processor = Siglip2Processor(image_processor=image_processor, tokenizer=tokenizer)
        else:
            raise
    # SigLIP2 processor: image_processor may have size or max_num_patches
    image_mean = getattr(processor, "image_mean", [0.5, 0.5, 0.5])
    image_std = getattr(processor, "image_std", [0.5, 0.5, 0.5])
    size = 384  # siglip2-so400m-patch14-384 uses 384
    if hasattr(processor, "image_processor") and processor.image_processor is not None:
        ip = processor.image_processor
        if hasattr(ip, "size") and ip.size:
            size = ip.size.get("height", ip.size) if isinstance(ip.size, dict) else ip.size
        elif hasattr(ip, "max_num_patches") and ip.patch_size:
            # max_num_patches = (H/patch)^2 for square; H = sqrt(max_num_patches) * patch_size
            import math
            size = int(math.sqrt(ip.max_num_patches) * ip.patch_size)
    return processor, image_mean, image_std, size


def build_transforms(image_mean, image_std, size: int, is_train: bool = True):
    """Build torchvision transforms for train/val."""
    if is_train:
        return Compose([
            RandomResizedCrop(size, scale=(0.8, 1.0)),
            RandomHorizontalFlip(),
            RandomRotation(15),
            RandomAdjustSharpness(2),
            ToTensor(),
            Normalize(mean=image_mean, std=image_std),
        ])
    return Compose([
        Resize((size, size)),
        ToTensor(),
        Normalize(mean=image_mean, std=image_std),
    ])


def load_hf_dataset(dataset_name: str, config: str | None = None, split: str | None = None):
    """Load dataset from Hugging Face Hub."""
    kwargs = {"path": dataset_name}
    if config:
        kwargs["name"] = config
    if split:
        kwargs["split"] = split
    return load_dataset(**kwargs)


def prepare_dataset_for_classification(
    dataset,
    labels_list: list[str],
    processor,
    train_transforms,
    val_transforms,
    test_size: float = 0.2,
    stratify_column: str = "label",
):
    """
    Prepare dataset with train/val split and transforms.
    Expects dataset with 'image' and 'label' columns.
    """
    from datasets import ClassLabel

    num_classes = len(labels_list)
    label2id = {lbl: i for i, lbl in enumerate(labels_list)}
    id2label = {i: lbl for i, lbl in enumerate(labels_list)}
    class_labels = ClassLabel(num_classes=num_classes, names=labels_list)

    def map_label(examples):
        labels = examples["label"]
        if all(isinstance(l, int) for l in labels):
            return examples
        examples["label"] = [class_labels.str2int(str(l)) for l in labels]
        return examples

    if "train" in dataset and "test" in dataset:
        train_ds = dataset["train"]
        test_ds = dataset["test"]
        train_ds = train_ds.map(map_label, batched=True)
        test_ds = test_ds.map(map_label, batched=True)
        train_ds = train_ds.cast_column("label", class_labels)
        test_ds = test_ds.cast_column("label", class_labels)

        def train_fn(examples):
            examples["pixel_values"] = [train_transforms(img.convert("RGB")) for img in examples["image"]]
            return examples

        def val_fn(examples):
            examples["pixel_values"] = [val_transforms(img.convert("RGB")) for img in examples["image"]]
            return examples

        train_ds.set_transform(train_fn)
        test_ds.set_transform(val_fn)
        return train_ds, test_ds, label2id, id2label

    ds = dataset["train"] if "train" in dataset else dataset
    ds = ds.map(map_label, batched=True)
    ds = ds.cast_column("label", class_labels)
    split = ds.train_test_split(test_size=test_size, shuffle=True, stratify_by_column=stratify_column)
    train_ds, val_ds = split["train"], split["test"]

    def train_fn(examples):
        examples["pixel_values"] = [train_transforms(img.convert("RGB")) for img in examples["image"]]
        return examples

    def val_fn(examples):
        examples["pixel_values"] = [val_transforms(img.convert("RGB")) for img in examples["image"]]
        return examples

    train_ds.set_transform(train_fn)
    val_ds.set_transform(val_fn)
    return train_ds, val_ds, label2id, id2label


def load_custom_folder_dataset(data_dir: str, labels_list: list[str] | None = None):
    """
    Load dataset from folder structure:
      data_dir/
        train/
          class_0/
            img1.jpg
          class_1/
            ...
        val/
          class_0/
          ...
    If labels_list is None, infer from subfolder names.
    """
    data_path = Path(data_dir)
    train_dir = data_path / "train"
    val_dir = data_path / "val"
    if not train_dir.is_dir():
        raise FileNotFoundError(f"Expected {train_dir} to exist with class subfolders")

    if labels_list is None:
        labels_list = sorted([d.name for d in train_dir.iterdir() if d.is_dir()])

    label2id = {lbl: i for i, lbl in enumerate(labels_list)}
    id2label = {i: lbl for i, lbl in enumerate(labels_list)}
    class_labels = ClassLabel(num_classes=len(labels_list), names=labels_list)

    train_images, train_labels = [], []
    val_images, val_labels = [], []
    for split_dir, imgs, lbls in [(train_dir, train_images, train_labels), (val_dir, val_images, val_labels)]:
        if not split_dir.is_dir():
            continue
        for cls_name in labels_list:
            cls_dir = split_dir / cls_name
            if not cls_dir.is_dir():
                continue
            for f in cls_dir.iterdir():
                if f.suffix.lower() in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                    imgs.append(str(f))
                    lbls.append(label2id[cls_name])

    if not train_images and not val_images:
        raise ValueError(f"No images found under {data_dir}")

    train_ds = None
    if train_images:
        train_ds = Dataset.from_dict({"image": train_images, "label": train_labels})
        train_ds = train_ds.cast_column("image", Image())
        train_ds = train_ds.cast_column("label", class_labels)
    val_ds = None
    if val_images:
        val_ds = Dataset.from_dict({"image": val_images, "label": val_labels})
        val_ds = val_ds.cast_column("image", Image())
        val_ds = val_ds.cast_column("label", class_labels)
    if not train_ds:
        train_ds = val_ds
        val_ds = None
    return train_ds, val_ds, label2id, id2label


def load_metadata_jsonl_dataset(data_dir: str, splits: list[str] | None = None):
    """
    Load dataset from S3/SageMaker structure:
        data_dir/
          train/
            images/
              *.jpg
            metadata.jsonl   <- {"image_path": "images/foo.jpg", "query": "text description"}
          val/
            images/
            metadata.jsonl
          test/
            images/
            metadata.jsonl

    metadata.jsonl: one JSON object per line with image_path and query.
    image_path is relative to split dir (e.g. "images/123.jpg" or "images/123.jpg").

    Returns:
        dict with keys "train", "val", "test" containing Datasets (or None if split missing).
    """
    if splits is None:
        splits = ["train", "val", "test"]

    data_path = Path(data_dir)
    result = {}

    for split in splits:
        split_dir = data_path / split
        meta_path = split_dir / "metadata.jsonl"
        images_dir = split_dir / "images"

        if not meta_path.exists():
            continue

        samples = []
        with open(meta_path, "r", encoding="utf-8") as f:
            for line_num, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    rec = json.loads(line)
                except json.JSONDecodeError as e:
                    raise ValueError(f"{meta_path}:{line_num} invalid JSON: {e}") from e
                image_path = rec.get("image_path")
                query = rec.get("query")
                if not image_path:
                    raise ValueError(f"{meta_path}:{line_num} missing image_path")
                if not query:
                    raise ValueError(f"{meta_path}:{line_num} missing query for image_path={image_path}")

                # Resolve image path: images/foo.jpg -> split_dir/images/foo.jpg
                image_path_clean = str(image_path).replace("\\", "/").lstrip("/")
                if image_path_clean.startswith("images/"):
                    image_path_clean = image_path_clean[len("images/") :]
                full_path = images_dir / image_path_clean
                if not full_path.exists():
                    raise FileNotFoundError(f"Image not found: {full_path}")

                samples.append({"image_path": str(full_path), "query": str(query)})

        if not samples:
            continue

        ds = Dataset.from_dict(
            {"image_path": [s["image_path"] for s in samples], "query": [s["query"] for s in samples]}
        )
        ds = ds.cast_column("image_path", Image())
        result[split] = ds

    return result
