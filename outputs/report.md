# Multimodal Transformers Demonstration

Generated at: 2026-02-09 05:34:56 UTC

## Use Case
Zero-shot image classification on CIFAR-10 using pre-trained multimodal transformer models.

## Run Configuration
- Dataset: `cifar10`
- Samples: `10000`
- Batch size: `64`
- Device: `mps`
- Models: `openai/clip-vit-base-patch32, laion/CLIP-ViT-B-32-laion2B-s34B-b79K`

## Metrics Comparison

| Model | Accuracy | Top-3 Accuracy | Macro F1 | Throughput (img/s) | Runtime (s) |
|---|---:|---:|---:|---:|---:|
| `laion/CLIP-ViT-B-32-laion2B-s34B-b79K` | 0.9376 | 0.9897 | 0.9374 | 164.77 | 60.69 |
| `openai/clip-vit-base-patch32` | 0.8821 | 0.9746 | 0.8814 | 158.22 | 63.20 |

## Best Model
`laion/CLIP-ViT-B-32-laion2B-s34B-b79K`

## Artifacts
- `metrics/*.json`: Full per-model metrics and per-class analysis.
- `predictions/*.jsonl`: Per-sample predictions with confidence and top-3 classes.
- `charts/*.png`: Confusion matrices and metric comparison charts.
- `samples/best_model_predictions.png`: Visual prediction examples.