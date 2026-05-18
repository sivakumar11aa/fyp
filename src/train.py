import argparse
import inspect
from pathlib import Path

import evaluate
import numpy as np
import pandas as pd
from datasets import Dataset
from sklearn.model_selection import train_test_split
from transformers import (
    AutoModelForSequenceClassification,
    AutoTokenizer,
    DataCollatorWithPadding,
    Trainer,
    TrainingArguments,
)

from src.config import DEFAULT_MODEL_NAME, LABELS
from src.data_prep import build_dataset


def tokenize_dataset(dataset: Dataset, tokenizer: AutoTokenizer, max_length: int) -> Dataset:
    return dataset.map(
        lambda batch: tokenizer(batch["text"], truncation=True, max_length=max_length),
        batched=True,
    )


def compute_metrics(eval_pred):
    accuracy = evaluate.load("accuracy")
    f1 = evaluate.load("f1")
    logits, labels = eval_pred
    predictions = np.argmax(logits, axis=-1)
    return {
        "accuracy": accuracy.compute(predictions=predictions, references=labels)["accuracy"],
        "macro_f1": f1.compute(predictions=predictions, references=labels, average="macro")["f1"],
    }


def train(args: argparse.Namespace) -> None:
    if not args.data.exists():
        print(f"{args.data} not found. Creating starter dataset with built-in seed clauses.")
        build_dataset(
            cuad_path=Path("data/raw/cuad/CUAD_v1.json"),
            tosdr_path=Path("data/raw/tosdr"),
            output_path=args.data,
            balance=True,
            include_seed=True,
        )

    df = pd.read_csv(args.data)
    df = df.dropna(subset=["text", "label"])
    df["label"] = df["label"].astype(int)
    if 0 < args.sample_frac < 1:
        df = (
            df.groupby("label", group_keys=False)
            .sample(frac=args.sample_frac, random_state=42)
            .sample(frac=1, random_state=42)
            .reset_index(drop=True)
        )
        print(f"Using sampled dataset: {len(df)} rows ({args.sample_frac:.0%} of each label).")

    train_df, eval_df = train_test_split(
        df[["text", "label"]],
        test_size=args.test_size,
        stratify=df["label"],
        random_state=42,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_name)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_name,
        num_labels=3,
        id2label=LABELS,
        label2id={name: idx for idx, name in LABELS.items()},
    )

    train_dataset = tokenize_dataset(Dataset.from_pandas(train_df), tokenizer, args.max_length)
    eval_dataset = tokenize_dataset(Dataset.from_pandas(eval_df), tokenizer, args.max_length)
    collator = DataCollatorWithPadding(tokenizer=tokenizer)

    training_kwargs = {
        "output_dir": str(args.output_dir),
        "learning_rate": args.learning_rate,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "num_train_epochs": args.epochs,
        "weight_decay": 0.01,
        "save_strategy": "epoch",
        "load_best_model_at_end": True,
        "metric_for_best_model": "macro_f1",
        "greater_is_better": True,
        "logging_steps": 25,
        "report_to": "none",
    }
    training_arg_names = inspect.signature(TrainingArguments).parameters
    if "evaluation_strategy" in training_arg_names:
        training_kwargs["evaluation_strategy"] = "epoch"
    else:
        training_kwargs["eval_strategy"] = "epoch"

    training_args = TrainingArguments(**training_kwargs)

    trainer_kwargs = {
        "model": model,
        "args": training_args,
        "train_dataset": train_dataset,
        "eval_dataset": eval_dataset,
        "data_collator": collator,
        "compute_metrics": compute_metrics,
    }
    trainer_arg_names = inspect.signature(Trainer).parameters
    if "tokenizer" in trainer_arg_names:
        trainer_kwargs["tokenizer"] = tokenizer
    elif "processing_class" in trainer_arg_names:
        trainer_kwargs["processing_class"] = tokenizer

    trainer = Trainer(**trainer_kwargs)
    trainer.train()
    trainer.evaluate()
    trainer.save_model(args.output_dir)
    tokenizer.save_pretrained(args.output_dir)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune LegalBERT for clause risk classification.")
    parser.add_argument("--data", type=Path, default=Path("data/processed/clauses.csv"))
    parser.add_argument("--model-name", default=DEFAULT_MODEL_NAME)
    parser.add_argument("--output-dir", type=Path, default=Path("models/legalbert-risk"))
    parser.add_argument("--epochs", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--learning-rate", type=float, default=2e-5)
    parser.add_argument("--max-length", type=int, default=256)
    parser.add_argument("--test-size", type=float, default=0.2)
    parser.add_argument(
        "--sample-frac",
        type=float,
        default=1.0,
        help="Use a stratified fraction of the dataset, e.g. 0.5 for half.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    train(parse_args())
