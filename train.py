"""
Fine-tune SigLIP2 (google/siglip2-so400m-patch14-384) for image classification.
"""

import argparse
import torch
from datasets import load_dataset
from evaluate import load as load_metric
from transformers import Trainer, TrainingArguments

from config import (
    BATCH_SIZE,
    DATASET_CONFIG,
    DATASET_NAME,
    DATA_DIR,
    EVAL_BATCH_SIZE,
    LEARNING_RATE,
    LOGS_DIR,
    MODEL_NAME,
    NUM_EPOCHS,
    OUTPUT_DIR,
    SAVE_TOTAL_LIMIT,
    USE_FP16,
    WARMUP_STEPS,
    WEIGHT_DECAY,
)
from dataset_utils import (
    build_transforms,
    get_processor_config,
    prepare_dataset_for_classification,
)


def get_model_class():
    """Get the appropriate image classification model class for SigLIP2."""
    try:
        from transformers import Siglip2ForImageClassification

        return Siglip2ForImageClassification
    except ImportError:
        pass
    try:
        from transformers import SiglipForImageClassification

        return SiglipForImageClassification
    except ImportError:
        pass
    from transformers import AutoModelForImageClassification

    return lambda *a, **kw: AutoModelForImageClassification.from_pretrained(*a, **kw)


def collate_fn(examples):
    """Collate batch for Trainer."""
    pixel_values = torch.stack([e["pixel_values"] for e in examples])
    labels = torch.tensor([e["label"] for e in examples], dtype=torch.long)
    return {"pixel_values": pixel_values, "labels": labels}


def main():
    parser = argparse.ArgumentParser(description="Fine-tune SigLIP2 for image classification")
    parser.add_argument("--dataset", default=DATASET_NAME, help="Hugging Face dataset or path to data folder")
    parser.add_argument("--output-dir", default=OUTPUT_DIR, help="Output directory for checkpoints")
    parser.add_argument("--epochs", type=int, default=NUM_EPOCHS)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    parser.add_argument("--lr", type=float, default=LEARNING_RATE)
    parser.add_argument("--local", action="store_true", help="Use local folder (DATA_DIR/train, DATA_DIR/val)")
    args = parser.parse_args()

    print(f"[SigLIP2] Loading model and processor: {MODEL_NAME}")
    processor, image_mean, image_std, size = get_processor_config(MODEL_NAME)
    train_transforms = build_transforms(image_mean, image_std, size, is_train=True)
    val_transforms = build_transforms(image_mean, image_std, size, is_train=False)

    if args.local:
        from dataset_utils import load_custom_folder_dataset

        train_ds, val_ds, label2id, id2label = load_custom_folder_dataset(DATA_DIR)
        labels_list = list(label2id.keys())
        # Apply transforms
        def train_fn(examples):
            examples["pixel_values"] = [train_transforms(img.convert("RGB")) for img in examples["image"]]
            return examples

        def val_fn(examples):
            examples["pixel_values"] = [val_transforms(img.convert("RGB")) for img in examples["image"]]
            return examples

        train_ds.set_transform(train_fn)
        if val_ds:
            val_ds.set_transform(val_fn)
    else:
        print(f"[SigLIP2] Loading dataset: {args.dataset}")
        dataset = load_dataset(args.dataset, DATASET_CONFIG, trust_remote_code=True)
        # Get labels from dataset
        if "train" in dataset:
            labels_feat = dataset["train"].features.get("label")
            if labels_feat and hasattr(labels_feat, "names"):
                labels_list = labels_feat.names
            else:
                labels_list = [str(i) for i in range(max(dataset["train"]["label"]) + 1)]
        else:
            labels_list = [str(i) for i in range(10)]  # fallback

        train_ds, val_ds, label2id, id2label = prepare_dataset_for_classification(
            dataset,
            labels_list=labels_list,
            processor=processor,
            train_transforms=train_transforms,
            val_transforms=val_transforms,
            test_size=0.2,
        )

    num_labels = len(label2id)
    print(f"[SigLIP2] Num classes: {num_labels}, Train: {len(train_ds)}, Val: {len(val_ds) if val_ds else 0}")

    ModelClass = get_model_class()
    print(f"[SigLIP2] Using model class: {ModelClass.__name__}")
    model = ModelClass.from_pretrained(MODEL_NAME, num_labels=num_labels)
    model.config.id2label = id2label
    model.config.label2id = label2id

    accuracy = load_metric("accuracy")

    def compute_metrics(eval_pred):
        preds = eval_pred.predictions.argmax(axis=1)
        return accuracy.compute(predictions=preds, references=eval_pred.label_ids)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        logging_dir=LOGS_DIR,
        evaluation_strategy="epoch",
        learning_rate=args.lr,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=EVAL_BATCH_SIZE,
        num_train_epochs=args.epochs,
        weight_decay=WEIGHT_DECAY,
        warmup_steps=WARMUP_STEPS,
        remove_unused_columns=False,
        save_strategy="epoch",
        load_best_model_at_end=True if val_ds else False,
        save_total_limit=SAVE_TOTAL_LIMIT,
        report_to="none",
        fp16=USE_FP16,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        eval_dataset=val_ds,
        data_collator=collate_fn,
        compute_metrics=compute_metrics,
        tokenizer=processor,
    )

    print("[SigLIP2] Starting training...")
    trainer.train()
    trainer.save_model(args.output_dir)
    if val_ds:
        metrics = trainer.evaluate()
        print(f"[SigLIP2] Final eval: {metrics}")
    print(f"[SigLIP2] Model saved to {args.output_dir}")


if __name__ == "__main__":
    main()
