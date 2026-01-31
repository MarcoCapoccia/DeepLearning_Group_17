
## Setup

```bash
pip install -r requirements.txt
```

## Train

```bash
python scripts/train.py --model_name bert-base-uncased --output_dir outputs --run_name agnews --epochs 5 --batch_size 16 --lr 2e-5 --max_length 128 --early_stopping
```

Use `--model_name distilbert-base-uncased` or `--model_name roberta-base` for other models. Run dir is `outputs/<run_name>__<model_name>/`, best checkpoint in `best/`.

## Evaluate

```bash
python scripts/evaluate.py --model_dir outputs/agnews__bert-base-uncased/best
```

Add `--save_analysis --max_misclassified 200 --max_low_confidence 200` to write confusion matrices, report, and CSVs under `best/analysis/`.

## Predict

Single text:

```bash
python scripts/predict.py --model_dir outputs/agnews__bert-base-uncased/best --text "Apple unveils new MacBook"
```

File (one text per line to CSV):

```bash
python scripts/predict.py --model_dir outputs/agnews__bert-base-uncased/best --input_file data/sample_texts.txt --output_file outputs/preds.csv
```
