import argparse
import csv
from pathlib import Path

import pyiqa
import torch
import torchvision.transforms.functional as TF
from PIL import Image


IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def image_tensor(path, size=None, device="cpu"):
    image = Image.open(path).convert("RGB")
    if size is not None and image.size != size:
        image = image.resize(size, Image.Resampling.LANCZOS)
    return image, TF.to_tensor(image).unsqueeze(0).to(device)


def normalize_stem(path):
    stem = path.stem
    return stem[len("restored_"):] if stem.startswith("restored_") else stem


def collect_pairs(gt_path, output_path):
    if gt_path.is_file() and output_path.is_file():
        return [(gt_path, output_path)]

    if not gt_path.is_dir() or not output_path.is_dir():
        raise ValueError("When using folder metrics, both --gt/--input and --output must be directories.")

    gt_by_stem = {
        path.stem: path
        for path in sorted(gt_path.iterdir())
        if path.is_file() and path.suffix.lower() in IMAGE_EXTS
    }
    pairs = []
    for output_file in sorted(output_path.iterdir()):
        if not output_file.is_file() or output_file.suffix.lower() not in IMAGE_EXTS:
            continue
        if output_file.stem.startswith("pred_texts_"):
            continue
        stem = normalize_stem(output_file)
        if stem in gt_by_stem:
            pairs.append((gt_by_stem[stem], output_file))
    return pairs


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", "--gt", dest="input", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--save", default="metrics_report.csv")
    parser.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument(
        "--metrics",
        nargs="+",
        default=["psnr", "ssimc", "lpips"],
    )
    args = parser.parse_args()

    input_path = Path(args.input)
    output_path = Path(args.output)
    save_path = Path(args.save)
    device = "cuda" if args.device == "auto" and torch.cuda.is_available() else args.device
    if device == "auto":
        device = "cpu"

    pairs = collect_pairs(input_path, output_path)
    if not pairs:
        raise FileNotFoundError(f"No matching GT/output image pairs found: {input_path} vs {output_path}")

    metrics = {
        metric_name: pyiqa.create_metric(metric_name, device=device)
        for metric_name in args.metrics
    }

    print(f"gt:     {input_path}")
    print(f"output: {output_path}")
    print(f"pairs:  {len(pairs)}")
    print(f"device: {device}")

    rows = []
    for gt_file, output_file in pairs:
        gt_image, gt_tensor = image_tensor(gt_file, device=device)
        output_image, output_tensor = image_tensor(output_file, size=gt_image.size, device=device)
        row = {
            "image": gt_file.name,
            "gt": str(gt_file),
            "output": str(output_file),
            "width": gt_image.size[0],
            "height": gt_image.size[1],
        }
        for metric_name, metric in metrics.items():
            row[metric_name] = metric(output_tensor, gt_tensor).mean().item()
        rows.append(row)

    averages = {"image": "AVERAGE", "gt": "", "output": "", "width": "", "height": ""}
    for metric_name in args.metrics:
        averages[metric_name] = sum(row[metric_name] for row in rows) / len(rows)

    fieldnames = ["image", "gt", "output", "width", "height", *args.metrics]
    with save_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
        writer.writerow(averages)

    for row in rows:
        metric_text = ", ".join(f"{name}: {row[name]:.6f}" for name in args.metrics)
        print(f"{row['image']}: {metric_text}")
    avg_text = ", ".join(f"{name}: {averages[name]:.6f}" for name in args.metrics)
    print(f"AVERAGE: {avg_text}")
    print(f"saved: {save_path}")


if __name__ == "__main__":
    main()
