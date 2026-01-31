#!/usr/bin/env python3
# predict single text or batch from file

import argparse
import csv
import os
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from agnews_scratch.config import ID2LABEL
from agnews_scratch.utils import get_device


def parse_args():
    parser = argparse.ArgumentParser(description="predict from model")
    parser.add_argument("--model_dir", type=str, required=True, help="path to best/")
    parser.add_argument("--text", type=str, default=None, help="single text")
    parser.add_argument("--input_file", type=str, default=None, help="one text per line")
    parser.add_argument("--output_file", type=str, default=None, help="out csv")
    parser.add_argument("--max_length", type=int, default=128, help="max seq length")
    parser.add_argument("--batch_size", type=int, default=32, help="batch size")
    return parser.parse_args()


def predict_single(model, tokenizer, text, device, max_length=128):
    model.eval()
    inputs = tokenizer(
        text,
        truncation=True,
        max_length=max_length,
        padding=True,
        return_tensors="pt"
    )
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits
        probabilities = torch.softmax(logits, dim=-1)
        predicted_id = torch.argmax(logits, dim=-1).item()
        score = probabilities[0][predicted_id].item()
    probs_dict = {
        "prob_world": probabilities[0][0].item(),
        "prob_sports": probabilities[0][1].item(),
        "prob_business": probabilities[0][2].item(),
        "prob_sci_tech": probabilities[0][3].item(),
    }
    predicted_label = ID2LABEL[predicted_id]
    return predicted_label, score, probs_dict


def main():
    args = parse_args()

    if args.text is None and args.input_file is None:
        raise ValueError("Must provide either --text or --input_file")
    if args.text is not None and args.input_file is not None:
        raise ValueError("Cannot provide both --text and --input_file")

    if not os.path.exists(args.model_dir):
        raise ValueError(f"Model directory does not exist: {args.model_dir}")

    device = get_device()
    print("device:", device)

    print("model", args.model_dir)
    model = AutoModelForSequenceClassification.from_pretrained(args.model_dir)
    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    model.to(device)
    model.eval()

    if args.text is not None:
        predicted_label, score, probs = predict_single(
            model, tokenizer, args.text, device, args.max_length
        )
        print("label:", predicted_label)
        print("score:", score)
        print("world", probs["prob_world"], "sports", probs["prob_sports"], "business", probs["prob_business"], "sci_tech", probs["prob_sci_tech"])

    else:
        print("input", args.input_file)
        with open(args.input_file, "r", encoding="utf-8") as f:
            texts = [line.strip() for line in f if line.strip()]

        print(len(texts), "texts")
        results = []
        for i in range(0, len(texts), args.batch_size):
            batch_texts = texts[i:i + args.batch_size]
            inputs = tokenizer(
                batch_texts,
                truncation=True,
                max_length=args.max_length,
                padding=True,
                return_tensors="pt"
            )
            inputs = {k: v.to(device) for k, v in inputs.items()}
            with torch.no_grad():
                outputs = model(**inputs)
                logits = outputs.logits
                probabilities = torch.softmax(logits, dim=-1)
                predicted_ids = torch.argmax(logits, dim=-1)
            for j, text in enumerate(batch_texts):
                pred_id = predicted_ids[j].item()
                pred_label = ID2LABEL[pred_id]
                score = probabilities[j][pred_id].item()
                results.append({
                    "text": text,
                    "predicted_label": pred_label,
                    "score": score,
                    "prob_world": probabilities[j][0].item(),
                    "prob_sports": probabilities[j][1].item(),
                    "prob_business": probabilities[j][2].item(),
                    "prob_sci_tech": probabilities[j][3].item(),
                })

        output_file = args.output_file
        if output_file is None:
            input_path = Path(args.input_file)
            output_file = input_path.parent / f"{input_path.stem}_predictions.csv"

        with open(output_file, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "text", "predicted_label", "score",
                    "prob_world", "prob_sports", "prob_business", "prob_sci_tech"
                ]
            )
            writer.writeheader()
            writer.writerows(results)

        print("out:", output_file)
        print(len(results), "predictions")


if __name__ == "__main__":
    main()
