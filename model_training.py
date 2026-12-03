"""Train the original CNN and save the checkpoint with the best validation F1."""

import argparse
import json
from copy import deepcopy
from pathlib import Path

import torch

from face_mask.artifacts import publish_training_run
from face_mask.data import ImageDataset, make_loader, split_dataset
from face_mask.engine import run_epoch
from face_mask.model import CNN
from face_mask.runtime import add_runtime_options, positive_int, resolve_device, seed_everything


def train(args):
    if not 0 < args.val_fraction < 1:
        raise ValueError("--val-fraction must be between 0 and 1.")
    if not 0 < args.learning_rate < float("inf"):
        raise ValueError("--learning-rate must be positive and finite.")
    checkpoint = args.checkpoint.parent.resolve() / args.checkpoint.name
    metrics_output = args.metrics_output.parent.resolve() / args.metrics_output.name
    output_targets = {checkpoint.resolve(), metrics_output.resolve()}
    if len(output_targets) != 2:
        raise ValueError("--metrics-output and --checkpoint must be different files.")
    dataset = ImageDataset(args.train_dir, labeled=True)
    for path in dataset.paths:
        if path.resolve() in output_targets:
            raise ValueError(f"Training outputs must not overwrite an input image: {path}")
    seed_everything(args.seed)
    device = resolve_device(args.device)
    train_set, validation_set = split_dataset(dataset, args.val_fraction, args.seed)
    train_loader = make_loader(train_set, args, device, shuffle=True, seed=args.seed)
    validation_loader = make_loader(validation_set, args, device, seed=args.seed)
    model = CNN().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
    history = []
    best_f1 = -1.0
    best_epoch = None
    best_weights = None

    for epoch in range(1, args.epochs + 1):
        training = run_epoch(model, train_loader, device, optimizer)
        validation = run_epoch(model, validation_loader, device)
        if validation["f1"] > best_f1:
            best_weights = deepcopy(model.state_dict())
            best_f1 = validation["f1"]
            best_epoch = epoch
        row = {"epoch": epoch, "train": training, "validation": validation}
        history.append(row)
        print(json.dumps(row, allow_nan=False), flush=True)

    report = {
        "device": str(device),
        "torch_version": str(torch.__version__),
        "seed": args.seed,
        "validation_fraction": args.val_fraction,
        "batch_size": args.batch_size,
        "learning_rate": args.learning_rate,
        "workers": args.workers,
        "best_epoch": best_epoch,
        "best_validation_f1": best_f1,
        "history": history,
    }
    publish_training_run(checkpoint, metrics_output, best_weights, report)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train-dir", type=Path, default=Path("train"))
    parser.add_argument("--checkpoint", type=Path, default=Path("ready_cnn.pkl"))
    parser.add_argument("--metrics-output", type=Path, default=Path("runs/metrics.json"))
    parser.add_argument("--epochs", type=positive_int, default=15)
    parser.add_argument("--learning-rate", type=float, default=0.001)
    parser.add_argument("--val-fraction", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    add_runtime_options(parser)
    args = parser.parse_args()
    try:
        train(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Training failed: {error}\n")


if __name__ == "__main__":
    main()
