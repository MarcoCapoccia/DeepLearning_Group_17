#!/usr/bin/env python3
# predict single or batch
import argparse
import csv
import sys
from pathlib import Path
from typing import List, Tuple

import torch
import numpy as np
from transformers import AutoTokenizer

# add src to path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from agnews_bert.config import ID_TO_LABEL, LABEL_NAMES
from agnews_bert.modeling import load_model_and_tokenizer
from agnews_bert.utils import get_device, load_json


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="predict labels")
    parser.add_argument("--model_dir", type=str, required=True, help="model dir")
    parser.add_argument("--model_name", type=str, default=None, help="HF model name")
    parser.add_argument("--text", type=str, default=None, help="single text")
    parser.add_argument("--input_file", type=str, default=None, help="one text per line")
    parser.add_argument("--output_file", type=str, default=None, help="out csv")
    parser.add_argument("--max_length", type=int, default=128, help="max seq length")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    return parser.parse_args()


def predict_single(
    model, tokenizer, text: str, max_length: int, device: torch.device
) -> Tuple[int, str, List[float]]:
    # single text to label id name probs
    model.eval()
    inputs = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=max_length,
        return_tensors="pt",
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probs = torch.softmax(logits, dim=-1).cpu().numpy()[0]

    predicted_id = int(np.argmax(probs))
    predicted_label = ID_TO_LABEL[predicted_id]

    return predicted_id, predicted_label, probs.tolist()


def predict_batch(
    model,
    tokenizer,
    texts: List[str],
    max_length: int,
    batch_size: int,
    device: torch.device,
) -> List[Tuple[int, str, List[float]]]:
    # batch of texts to list of label id name probs
    model.eval()
    results = []

    for i in range(0, len(texts), batch_size):
        batch_texts = texts[i : i + batch_size]
        inputs = tokenizer(
            batch_texts,
            truncation=True,
            padding=True,
            max_length=max_length,
            return_tensors="pt",
        )
        inputs = {k: v.to(device) for k, v in inputs.items()}

        with torch.no_grad():
            outputs = model(**inputs)
            logits = outputs.logits
            probs = torch.softmax(logits, dim=-1).cpu().numpy()

        batch_predicted_ids = np.argmax(probs, axis=1)
        for j, pred_id in enumerate(batch_predicted_ids):
            predicted_label = ID_TO_LABEL[int(pred_id)]
            results.append((int(pred_id), predicted_label, probs[j].tolist()))

    return results


def main():
    args = parse_args()

    if not args.text and not args.input_file:
        raise ValueError("Either --text or --input_file must be provided")

    if args.input_file and not args.output_file:
        raise ValueError("--output_file is required when using --input_file")

    model_dir = Path(args.model_dir)
    if not model_dir.exists():
        raise ValueError(f"Model directory does not exist: {model_dir}")

    print(f"load {model_dir}")

    model, tokenizer = load_model_and_tokenizer(
        model_name=args.model_name or "bert-base-uncased",
        model_dir=str(model_dir),
    )

    label_mapping_path = model_dir / "label_mapping.json"
    if label_mapping_path.exists():
        label_mapping = load_json(str(label_mapping_path))
    else:
        label_mapping = ID_TO_LABEL

    device = get_device()
    model.to(device)

    if args.text:
        predicted_id, predicted_label, probs = predict_single(
            model, tokenizer, args.text, args.max_length, device
        )
        print(f"label {predicted_label} conf {probs[predicted_id]:.4f}")
        for idx, label_name in enumerate(LABEL_NAMES):
            print(f"  {label_name} {probs[idx]:.4f}")

    elif args.input_file:
        input_file = Path(args.input_file)
        if not input_file.exists():
            raise ValueError(f"Input file does not exist: {input_file}")

        with open(input_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]
        print(f"n={len(texts)}")

        results = predict_batch(
            model, tokenizer, texts, args.max_length, args.batch_size, device
        )

        output_file = Path(args.output_file)
        output_file.parent.mkdir(parents=True, exist_ok=True)

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            # Header
            writer.writerow(
                [
                    "text",
                    "predicted_label",
                    "score",
                    "prob_world",
                    "prob_sports",
                    "prob_business",
                    "prob_sci_tech",
                ]
            )
            for text, (pred_id, pred_label, probs) in zip(texts, results):
                writer.writerow(
                    [
                        text,
                        pred_label,
                        f"{probs[pred_id]:.4f}",
                        f"{probs[0]:.4f}",
                        f"{probs[1]:.4f}",
                        f"{probs[2]:.4f}",
                        f"{probs[3]:.4f}",
                    ]
                )

        print(f"out {output_file}")


if __name__ == "__main__":
    main()

