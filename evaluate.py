"""Report loss, accuracy, F1 and ROC-AUC on a labeled image folder."""

import argparse
import json
from pathlib import Path
from pickle import UnpicklingError

from face_mask.data import ImageDataset, make_loader
from face_mask.engine import run_epoch
from face_mask.model import load_model
from face_mask.runtime import add_runtime_options, resolve_device


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input_folder", type=Path)
    parser.add_argument("--checkpoint", type=Path, default=Path("ready_cnn.pkl"))
    add_runtime_options(parser)
    args = parser.parse_args()
    try:
        device = resolve_device(args.device)
        dataset = ImageDataset(args.input_folder, labeled=True)
        model = load_model(args.checkpoint, device)
        metrics = run_epoch(model, make_loader(dataset, args, device), device)
        print(json.dumps(metrics, allow_nan=False))
    except (OSError, ValueError, RuntimeError, UnpicklingError) as error:
        parser.exit(1, f"Evaluation failed: {error}\n")


if __name__ == "__main__":
    main()
