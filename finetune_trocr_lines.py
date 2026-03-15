from __future__ import annotations

import argparse
import random
from pathlib import Path
import sys

import pandas as pd
from PIL import Image
import torch
from torch.utils.data import Dataset
from transformers import (
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments,
    TrOCRProcessor,
    VisionEncoderDecoderModel,
)

sys.path.append(str(Path(__file__).resolve().parent))
import pipeline_utils as pu


class TrocrLineDataset(Dataset):
    def __init__(self, manifest_df: pd.DataFrame, processor: TrOCRProcessor):
        self.records = manifest_df.to_dict("records")
        self.processor = processor

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        row = self.records[idx]
        image = Image.open(row["image_path"]).convert("RGB")
        pixel_values = self.processor(images=image, return_tensors="pt").pixel_values.squeeze(0)
        labels = self.processor.tokenizer(
            row["text"],
            padding="max_length",
            max_length=128,
            truncation=True,
            return_tensors="pt",
        ).input_ids.squeeze(0)
        labels[labels == self.processor.tokenizer.pad_token_id] = -100
        return {
            "pixel_values": pixel_values,
            "labels": labels,
        }


def collate_fn(batch: list[dict[str, torch.Tensor]]) -> dict[str, torch.Tensor]:
    pixel_values = torch.stack([item["pixel_values"] for item in batch])
    labels = torch.stack([item["labels"] for item in batch])
    return {
        "pixel_values": pixel_values,
        "labels": labels,
    }


def evaluate_model_on_manifest(
    manifest_df: pd.DataFrame,
    processor: TrOCRProcessor,
    model: VisionEncoderDecoderModel,
    batch_size: int = 8,
) -> pd.DataFrame:
    rows = []
    for start in range(0, len(manifest_df), batch_size):
        batch_df = manifest_df.iloc[start : start + batch_size]
        images = [Image.open(path).convert("RGB") for path in batch_df["image_path"]]
        refs = batch_df["text"].tolist()
        pixel_values = processor(images=images, return_tensors="pt").pixel_values.to(model.device)
        with torch.no_grad():
            generated_ids = model.generate(pixel_values, max_new_tokens=64)
        preds = processor.batch_decode(generated_ids, skip_special_tokens=True)
        for (_, row), pred, ref in zip(batch_df.iterrows(), preds, refs):
            rows.append(
                {
                    "document": row["document"],
                    "page": row["page"],
                    "line_index": row["line_index"],
                    "reference": ref,
                    "prediction": pred,
                    "cer": pu.cer(ref, pred),
                    "wer": pu.wer(ref, pred),
                }
            )
    return pd.DataFrame(rows)


def build_page_split(manifest_df: pd.DataFrame, val_ratio: float = 0.2, seed: int = 42) -> tuple[pd.DataFrame, pd.DataFrame]:
    page_keys = manifest_df[["document", "page"]].drop_duplicates().to_dict("records")
    rng = random.Random(seed)
    rng.shuffle(page_keys)
    val_count = max(1, int(len(page_keys) * val_ratio))
    val_pages = {(row["document"], row["page"]) for row in page_keys[:val_count]}

    is_val = manifest_df.apply(lambda row: (row["document"], row["page"]) in val_pages, axis=1)
    train_df = manifest_df.loc[~is_val].reset_index(drop=True)
    val_df = manifest_df.loc[is_val].reset_index(drop=True)
    return train_df, val_df


def main() -> None:
    parser = argparse.ArgumentParser(description="Fine-tune TrOCR on extracted line pairs.")
    parser.add_argument("--output-dir", default="artifacts/finetune_run", help="Directory for manifests, checkpoints, and metrics.")
    parser.add_argument("--steps", type=int, default=150, help="Max training steps.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device train batch size.")
    parser.add_argument("--lr", type=float, default=5e-5, help="Learning rate.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--zoom", type=float, default=2.0, help="PDF rendering zoom.")
    args = parser.parse_args()

    random.seed(args.seed)
    torch.manual_seed(args.seed)

    repo_root = Path(__file__).resolve().parent
    output_dir = repo_root / args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Exporting line dataset...")
    manifest_df, manifest_path = pu.export_line_dataset(output_dir / "line_dataset", zoom=args.zoom)
    print(f"Manifest: {manifest_path}")
    print(f"Extracted lines: {len(manifest_df)}")

    if manifest_df.empty:
        raise RuntimeError("No line pairs were extracted. Cannot fine-tune.")

    train_df, val_df = build_page_split(manifest_df, seed=args.seed)
    print(f"Train lines: {len(train_df)} | Val lines: {len(val_df)}")

    processor, model = pu.load_trocr_components()
    model.config.decoder_start_token_id = processor.tokenizer.cls_token_id
    model.config.pad_token_id = processor.tokenizer.pad_token_id
    model.config.eos_token_id = processor.tokenizer.sep_token_id
    model.config.vocab_size = model.config.decoder.vocab_size

    train_dataset = TrocrLineDataset(train_df, processor)
    val_dataset = TrocrLineDataset(val_df, processor)

    print("Running baseline evaluation on validation lines...")
    baseline_df = evaluate_model_on_manifest(val_df, processor, model)
    baseline_df.to_csv(output_dir / "baseline_val_predictions.csv", index=False)

    training_args = Seq2SeqTrainingArguments(
        output_dir=str(output_dir / "checkpoints"),
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        max_steps=args.steps,
        warmup_steps=max(5, args.steps // 10),
        logging_steps=max(5, args.steps // 10),
        save_steps=args.steps,
        eval_steps=max(10, args.steps // 5),
        evaluation_strategy="steps",
        save_strategy="steps",
        predict_with_generate=False,
        report_to=[],
        remove_unused_columns=False,
        fp16=torch.cuda.is_available(),
        seed=args.seed,
    )

    trainer = Seq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        data_collator=collate_fn,
    )

    print("Starting fine-tuning...")
    trainer.train()

    tuned_dir = output_dir / "tuned_model"
    trainer.save_model(str(tuned_dir))
    processor.save_pretrained(str(tuned_dir))

    print("Running post-fine-tuning evaluation on validation lines...")
    tuned_processor = TrOCRProcessor.from_pretrained(str(tuned_dir))
    tuned_model = VisionEncoderDecoderModel.from_pretrained(str(tuned_dir))
    tuned_model.to(model.device)
    tuned_df = evaluate_model_on_manifest(val_df, tuned_processor, tuned_model)
    tuned_df.to_csv(output_dir / "tuned_val_predictions.csv", index=False)

    summary = pd.DataFrame(
        [
            {
                "stage": "baseline",
                "cer": baseline_df["cer"].mean(),
                "wer": baseline_df["wer"].mean(),
                "num_val_lines": len(baseline_df),
            },
            {
                "stage": "fine_tuned",
                "cer": tuned_df["cer"].mean(),
                "wer": tuned_df["wer"].mean(),
                "num_val_lines": len(tuned_df),
            },
        ]
    )
    summary.to_csv(output_dir / "finetune_summary.csv", index=False)

    print(summary.to_string(index=False))
    print(f"Saved outputs under {output_dir}")


if __name__ == "__main__":
    main()
