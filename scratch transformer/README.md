## Setup

```bash
pip install -r requirements.txt
```

Run from repo root with `PYTHONPATH=src`, e.g. `PYTHONPATH=src python scripts/train.py ...`.

## Train

```bash
python scripts/train.py --model_size small --output_dir outputs --run_name agnews --epochs 10 --batch_size 16 --lr 3e-4 --max_length 128 --early_stopping
```

Use `--model_size medium` or `--model_size big` for larger models. Run dir is `outputs/<run_name>__scratch_<model_size>/`, best checkpoint in `best/`.

## Evaluate

```bash
python scripts/evaluate.py --model_dir outputs/agnews__scratch_small/best
```

Add `--save_analysis --max_misclassified 200 --max_low_confidence 200` to write confusion matrices, report, and CSVs under `best/analysis/`.

## Predict

Single text:

```bash
python scripts/predict.py --model_dir outputs/agnews__scratch_small/best --text "Apple unveils new MacBook"
```

File (one text per line to CSV):

```bash
python scripts/predict.py --model_dir outputs/agnews__scratch_small/best --input_file data/sample_texts.txt --output_file outputs/preds.csv
```
