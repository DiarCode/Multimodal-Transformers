# Multimodal Transformers Demo (Pre-trained, No Training)

This project demonstrates a production-style **multimodal transformer** workflow using pre-trained models and a standard dataset.

## Selected Use Case

- Task: Zero-shot image classification
- Dataset: `cifar10` test split (from Hugging Face Datasets)
- Models:
  - `openai/clip-vit-base-patch32`
  - `laion/CLIP-ViT-B-32-laion2B-s34B-b79K`

No fine-tuning is performed.

## Setup (uv)

```bash
uv sync
```

## Run the full demo

```bash
uv run mm-demo --max-samples 1000 --batch-size 32 --device auto
```

Optional:

```bash
uv run mm-demo --max-samples 3000 --batch-size 64
uv run mm-demo --models "openai/clip-vit-base-patch32"
```

## Outputs

After running, artifacts are saved under `outputs/`:

- `outputs/summary.json`: high-level comparison + best model
- `outputs/report.md`: markdown report for analysis/reporting
- `outputs/metrics/*.json`: per-model detailed metrics and per-class scores
- `outputs/predictions/*.jsonl`: per-image predictions and confidences
- `outputs/charts/*.png`: confusion matrices, metric comparison, throughput, per-class accuracy
- `outputs/samples/best_model_predictions.png`: qualitative sample visualization

## Validation

Run again and verify artifacts:

```bash
uv run mm-demo --max-samples 500
ls -la outputs
ls -la outputs/charts outputs/metrics outputs/predictions outputs/samples
```
