from __future__ import annotations

import argparse
import json
import random
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
import torch
from datasets import load_dataset
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score, precision_score, recall_score
from tqdm.auto import tqdm
from transformers import AutoModel, AutoProcessor


DEFAULT_MODELS = [
    "openai/clip-vit-base-patch32",
    "laion/CLIP-ViT-B-32-laion2B-s34B-b79K",
]

CIFAR10_LABEL_PROMPT_MAP = {
    "airplane": "airplane",
    "automobile": "car",
    "bird": "bird",
    "cat": "cat",
    "deer": "deer",
    "dog": "dog",
    "frog": "frog",
    "horse": "horse",
    "ship": "ship",
    "truck": "truck",
}


@dataclass
class RunConfig:
    dataset_name: str
    max_samples: int
    batch_size: int
    seed: int
    device: str
    model_ids: list[str]
    output_dir: Path


def parse_args() -> RunConfig:
    parser = argparse.ArgumentParser(
        description="Multimodal Transformer demo: zero-shot image classification with pre-trained models."
    )
    parser.add_argument("--dataset", default="cifar10", choices=["cifar10"], help="Dataset to evaluate.")
    parser.add_argument("--max-samples", type=int, default=1000, help="Number of test samples to evaluate.")
    parser.add_argument("--batch-size", type=int, default=32, help="Batch size for inference.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument(
        "--device",
        default="auto",
        help="Device to run on: auto, cpu, cuda, or mps.",
    )
    parser.add_argument(
        "--models",
        default=",".join(DEFAULT_MODELS),
        help="Comma-separated Hugging Face model IDs.",
    )
    parser.add_argument("--output-dir", default="outputs", help="Directory for reports and artifacts.")
    args = parser.parse_args()

    model_ids = [m.strip() for m in args.models.split(",") if m.strip()]
    if not model_ids:
        raise ValueError("At least one model must be specified via --models")

    return RunConfig(
        dataset_name=args.dataset,
        max_samples=args.max_samples,
        batch_size=args.batch_size,
        seed=args.seed,
        device=args.device,
        model_ids=model_ids,
        output_dir=Path(args.output_dir),
    )


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device_arg: str) -> str:
    if device_arg == "auto":
        if torch.cuda.is_available():
            return "cuda"
        if torch.backends.mps.is_available():
            return "mps"
        return "cpu"
    if device_arg == "cuda" and not torch.cuda.is_available():
        print("Requested cuda but CUDA is unavailable. Falling back to cpu.")
        return "cpu"
    if device_arg == "mps" and not torch.backends.mps.is_available():
        print("Requested mps but MPS is unavailable. Falling back to cpu.")
        return "cpu"
    return device_arg


def slugify_model_id(model_id: str) -> str:
    return model_id.replace("/", "__").replace(":", "_")


def load_cifar10(max_samples: int) -> tuple[list[Any], list[int], list[str]]:
    split = "test" if max_samples <= 0 else f"test[:{max_samples}]"
    dataset = load_dataset("cifar10", split=split)
    images = dataset["img"]
    labels = dataset["label"]
    class_names = dataset.features["label"].names
    return images, labels, class_names


def build_prompts(class_names: list[str]) -> list[str]:
    prompts = []
    for class_name in class_names:
        prompt_label = CIFAR10_LABEL_PROMPT_MAP.get(class_name, class_name)
        prompts.append(f"a photo of a {prompt_label}.")
    return prompts


def extract_embedding_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if hasattr(output, "text_embeds") and output.text_embeds is not None:
        return output.text_embeds
    if hasattr(output, "image_embeds") and output.image_embeds is not None:
        return output.image_embeds
    if hasattr(output, "pooler_output") and output.pooler_output is not None:
        return output.pooler_output
    if hasattr(output, "last_hidden_state") and output.last_hidden_state is not None:
        return output.last_hidden_state[:, 0, :]
    raise TypeError(f"Unsupported model output type for embedding extraction: {type(output)}")


def compute_scores(
    model: AutoModel,
    processor: AutoProcessor,
    images: list[Any],
    text_features: torch.Tensor,
    batch_size: int,
    device: str,
) -> tuple[list[int], list[float], list[list[int]]]:
    preds: list[int] = []
    confidences: list[float] = []
    top3_ids_per_sample: list[list[int]] = []
    max_k = min(3, text_features.shape[0])

    if hasattr(model, "logit_scale"):
        logit_scale = model.logit_scale.exp().item()
    else:
        logit_scale = 1.0

    for start in tqdm(range(0, len(images), batch_size), desc="Inference", leave=False):
        batch_images = images[start : start + batch_size]
        image_inputs = processor(images=batch_images, return_tensors="pt").to(device)
        with torch.no_grad():
            image_features = extract_embedding_tensor(model.get_image_features(**image_inputs))
            image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
            logits = logit_scale * (image_features @ text_features.T)
            probs = logits.softmax(dim=-1)

        batch_preds = probs.argmax(dim=-1).cpu().tolist()
        batch_conf = probs.max(dim=-1).values.cpu().tolist()
        batch_topk = probs.topk(k=max_k, dim=-1).indices.cpu().tolist()
        preds.extend(batch_preds)
        confidences.extend(batch_conf)
        top3_ids_per_sample.extend(batch_topk)

    return preds, confidences, top3_ids_per_sample


def evaluate_model(
    model_id: str,
    images: list[Any],
    y_true: list[int],
    class_names: list[str],
    prompts: list[str],
    batch_size: int,
    device: str,
) -> tuple[dict[str, Any], list[dict[str, Any]], np.ndarray]:
    print(f"\nEvaluating: {model_id}")
    model_start = time.time()
    processor = AutoProcessor.from_pretrained(model_id)
    model = AutoModel.from_pretrained(model_id).to(device)
    model.eval()

    text_inputs = processor(text=prompts, padding=True, return_tensors="pt").to(device)
    with torch.no_grad():
        text_features = extract_embedding_tensor(model.get_text_features(**text_inputs))
        text_features = text_features / text_features.norm(p=2, dim=-1, keepdim=True)

    y_pred, confidences, topk_ids = compute_scores(
        model=model,
        processor=processor,
        images=images,
        text_features=text_features,
        batch_size=batch_size,
        device=device,
    )
    elapsed = time.time() - model_start

    y_true_np = np.array(y_true)
    y_pred_np = np.array(y_pred)
    top3_correct = 0
    for index, true_label in enumerate(y_true):
        if true_label in topk_ids[index]:
            top3_correct += 1

    report = classification_report(y_true, y_pred, output_dict=True, target_names=class_names, zero_division=0)
    cm = confusion_matrix(y_true, y_pred, labels=list(range(len(class_names))))

    class_metrics = {}
    for class_idx, class_name in enumerate(class_names):
        class_mask = y_true_np == class_idx
        class_accuracy = float(np.mean(y_pred_np[class_mask] == class_idx)) if np.any(class_mask) else 0.0
        class_metrics[class_name] = {
            "accuracy": class_accuracy,
            "precision": float(report[class_name]["precision"]),
            "recall": float(report[class_name]["recall"]),
            "f1": float(report[class_name]["f1-score"]),
            "support": int(report[class_name]["support"]),
        }

    metrics = {
        "model_id": model_id,
        "samples": len(y_true),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "top3_accuracy": float(top3_correct / len(y_true)),
        "macro_precision": float(precision_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_recall": float(recall_score(y_true, y_pred, average="macro", zero_division=0)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "runtime_seconds": float(elapsed),
        "throughput_images_per_second": float(len(y_true) / elapsed if elapsed > 0 else 0),
        "class_metrics": class_metrics,
    }

    predictions = []
    for idx, (y_t, y_p, conf, topk) in enumerate(zip(y_true, y_pred, confidences, topk_ids)):
        predictions.append(
            {
                "index": idx,
                "true_label_id": int(y_t),
                "true_label_name": class_names[y_t],
                "predicted_label_id": int(y_p),
                "predicted_label_name": class_names[y_p],
                "confidence": float(conf),
                "top3_label_ids": [int(x) for x in topk],
                "top3_label_names": [class_names[x] for x in topk],
            }
        )

    del model
    if device == "cuda":
        torch.cuda.empty_cache()

    return metrics, predictions, cm


def ensure_output_dirs(output_dir: Path) -> dict[str, Path]:
    paths = {
        "root": output_dir,
        "metrics": output_dir / "metrics",
        "predictions": output_dir / "predictions",
        "charts": output_dir / "charts",
        "samples": output_dir / "samples",
    }
    for path in paths.values():
        path.mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, payload: Any) -> None:
    with path.open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def write_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    with path.open("w", encoding="utf-8") as f:
        for record in records:
            f.write(json.dumps(record) + "\n")


def plot_confusion_matrix(cm: np.ndarray, class_names: list[str], title: str, path: Path) -> None:
    fig, ax = plt.subplots(figsize=(9, 7))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=class_names, yticklabels=class_names, ax=ax)
    ax.set_title(title)
    ax.set_xlabel("Predicted label")
    ax.set_ylabel("True label")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


def plot_metric_comparison(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    metric_names = ["accuracy", "top3_accuracy", "macro_f1"]
    model_names = [row["model_id"] for row in summary_rows]
    x_positions = np.arange(len(model_names))
    width = 0.23

    fig, ax = plt.subplots(figsize=(10, 6))
    for idx, metric_name in enumerate(metric_names):
        values = [row[metric_name] for row in summary_rows]
        ax.bar(x_positions + idx * width, values, width=width, label=metric_name)

    ax.set_xticks(x_positions + width)
    ax.set_xticklabels(model_names, rotation=15, ha="right")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Score")
    ax.set_title("Model Metric Comparison")
    ax.legend()
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_throughput(summary_rows: list[dict[str, Any]], output_path: Path) -> None:
    model_names = [row["model_id"] for row in summary_rows]
    throughputs = [row["throughput_images_per_second"] for row in summary_rows]

    fig, ax = plt.subplots(figsize=(10, 6))
    ax.bar(model_names, throughputs, color="#5A9BD5")
    ax.set_ylabel("Images / second")
    ax.set_title("Inference Throughput Comparison")
    ax.tick_params(axis="x", rotation=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_best_model_class_accuracy(best_metrics: dict[str, Any], output_path: Path) -> None:
    class_names = list(best_metrics["class_metrics"].keys())
    class_acc = [best_metrics["class_metrics"][class_name]["accuracy"] for class_name in class_names]

    fig, ax = plt.subplots(figsize=(11, 6))
    ax.bar(class_names, class_acc, color="#56B4E9")
    ax.set_ylim(0, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title(f"Per-Class Accuracy ({best_metrics['model_id']})")
    ax.tick_params(axis="x", rotation=30)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160)
    plt.close(fig)


def plot_best_model_samples(
    images: list[Any],
    predictions: list[dict[str, Any]],
    output_path: Path,
    seed: int,
    n_examples: int = 16,
) -> None:
    rng = np.random.default_rng(seed)
    chosen_indices = rng.choice(len(predictions), size=min(n_examples, len(predictions)), replace=False)
    cols = 4
    rows = int(np.ceil(len(chosen_indices) / cols))

    fig, axes = plt.subplots(rows, cols, figsize=(13, 10))
    axes = np.array(axes).reshape(rows, cols)

    for ax in axes.flatten():
        ax.axis("off")

    for subplot_idx, sample_idx in enumerate(chosen_indices):
        prediction = predictions[int(sample_idx)]
        row = subplot_idx // cols
        col = subplot_idx % cols
        ax = axes[row, col]
        ax.imshow(images[int(sample_idx)])
        ax.axis("off")
        is_correct = prediction["true_label_id"] == prediction["predicted_label_id"]
        title_color = "green" if is_correct else "red"
        ax.set_title(
            f"T:{prediction['true_label_name']}\nP:{prediction['predicted_label_name']} ({prediction['confidence']:.2f})",
            fontsize=8,
            color=title_color,
        )

    fig.suptitle("Best Model: Sample Predictions", fontsize=14)
    fig.tight_layout()
    fig.savefig(output_path, dpi=170)
    plt.close(fig)


def write_report(
    config: RunConfig,
    summary_rows: list[dict[str, Any]],
    best_model_id: str,
    dataset_size: int,
    report_path: Path,
) -> None:
    generated_at = datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    header = [
        "# Multimodal Transformers Demonstration",
        "",
        f"Generated at: {generated_at}",
        "",
        "## Use Case",
        "Zero-shot image classification on CIFAR-10 using pre-trained multimodal transformer models.",
        "",
        "## Run Configuration",
        f"- Dataset: `{config.dataset_name}`",
        f"- Samples: `{dataset_size}`",
        f"- Batch size: `{config.batch_size}`",
        f"- Device: `{config.device}`",
        f"- Models: `{', '.join(config.model_ids)}`",
        "",
        "## Metrics Comparison",
        "",
        "| Model | Accuracy | Top-3 Accuracy | Macro F1 | Throughput (img/s) | Runtime (s) |",
        "|---|---:|---:|---:|---:|---:|",
    ]

    for row in summary_rows:
        header.append(
            f"| `{row['model_id']}` | {row['accuracy']:.4f} | {row['top3_accuracy']:.4f} | {row['macro_f1']:.4f} | "
            f"{row['throughput_images_per_second']:.2f} | {row['runtime_seconds']:.2f} |"
        )

    footer = [
        "",
        f"## Best Model",
        f"`{best_model_id}`",
        "",
        "## Artifacts",
        "- `metrics/*.json`: Full per-model metrics and per-class analysis.",
        "- `predictions/*.jsonl`: Per-sample predictions with confidence and top-3 classes.",
        "- `charts/*.png`: Confusion matrices and metric comparison charts.",
        "- `samples/best_model_predictions.png`: Visual prediction examples.",
    ]

    report_path.write_text("\n".join(header + footer), encoding="utf-8")


def main() -> None:
    config = parse_args()
    set_seed(config.seed)
    device = resolve_device(config.device)
    config.device = device
    output_paths = ensure_output_dirs(config.output_dir)

    print(f"Using device: {device}")
    print(f"Loading dataset: {config.dataset_name}")
    images, y_true, class_names = load_cifar10(config.max_samples)
    print(f"Loaded {len(images)} samples.")

    prompts = build_prompts(class_names)
    summary_rows: list[dict[str, Any]] = []
    metrics_per_model: dict[str, dict[str, Any]] = {}
    predictions_per_model: dict[str, list[dict[str, Any]]] = {}

    for model_id in config.model_ids:
        metrics, predictions, cm = evaluate_model(
            model_id=model_id,
            images=images,
            y_true=y_true,
            class_names=class_names,
            prompts=prompts,
            batch_size=config.batch_size,
            device=device,
        )

        model_slug = slugify_model_id(model_id)
        write_json(output_paths["metrics"] / f"{model_slug}.json", metrics)
        write_jsonl(output_paths["predictions"] / f"{model_slug}.jsonl", predictions)
        plot_confusion_matrix(
            cm=cm,
            class_names=class_names,
            title=f"Confusion Matrix - {model_id}",
            path=output_paths["charts"] / f"confusion_{model_slug}.png",
        )

        summary_rows.append(
            {
                "model_id": model_id,
                "accuracy": metrics["accuracy"],
                "top3_accuracy": metrics["top3_accuracy"],
                "macro_f1": metrics["macro_f1"],
                "throughput_images_per_second": metrics["throughput_images_per_second"],
                "runtime_seconds": metrics["runtime_seconds"],
            }
        )
        metrics_per_model[model_id] = metrics
        predictions_per_model[model_id] = predictions

    summary_rows.sort(key=lambda x: x["accuracy"], reverse=True)
    best_model_id = summary_rows[0]["model_id"]
    best_metrics = metrics_per_model[best_model_id]
    best_predictions = predictions_per_model[best_model_id]

    write_json(output_paths["root"] / "summary.json", {"models": summary_rows, "best_model": best_model_id})
    plot_metric_comparison(summary_rows, output_paths["charts"] / "metric_comparison.png")
    plot_throughput(summary_rows, output_paths["charts"] / "throughput_comparison.png")
    plot_best_model_class_accuracy(best_metrics, output_paths["charts"] / "best_model_class_accuracy.png")
    plot_best_model_samples(
        images=images,
        predictions=best_predictions,
        output_path=output_paths["samples"] / "best_model_predictions.png",
        seed=config.seed,
    )
    write_report(
        config=config,
        summary_rows=summary_rows,
        best_model_id=best_model_id,
        dataset_size=len(images),
        report_path=output_paths["root"] / "report.md",
    )

    print("\nRun complete.")
    print(f"Best model: {best_model_id}")
    print(f"Summary saved to: {output_paths['root'] / 'summary.json'}")
    print(f"Report saved to: {output_paths['root'] / 'report.md'}")


if __name__ == "__main__":
    main()
