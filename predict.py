"""Predict one binary label per image and write a headerless CSV."""

import argparse
import csv
from pathlib import Path
from pickle import UnpicklingError

import torch

from face_mask.artifacts import atomic_output
from face_mask.data import ImageDataset, make_loader
from face_mask.model import load_model
from face_mask.runtime import add_runtime_options, resolve_device


def predict(args):
    device = resolve_device(args.device)
    dataset = ImageDataset(args.input_folder, labeled=False)
    output = args.output.resolve()
    if output == args.checkpoint.resolve() or any(output == path.resolve() for path in dataset.paths):
        raise ValueError("--output must not point to the checkpoint or an input image.")
    model = load_model(args.checkpoint, device)
    loader = make_loader(dataset, args, device)
    with atomic_output(args.output) as temporary:
        with temporary.open("w", newline="", encoding="utf-8") as handle, torch.inference_mode():
            writer = csv.writer(handle, lineterminator="\n")
            for images, filenames in loader:
                outputs = model(images.to(device, non_blocking=True))
                writer.writerows(zip(filenames, outputs.argmax(dim=1).tolist(), strict=True))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_folder", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("ready_cnn.pkl"))
    parser.add_argument("--output", type=Path, default=Path("prediction.csv"))
    add_runtime_options(parser)
    args = parser.parse_args()
    try:
        predict(args)
    except (OSError, ValueError, RuntimeError, UnpicklingError) as error:
        parser.exit(1, f"Prediction failed: {error}\n")


if __name__ == "__main__":
    main()
