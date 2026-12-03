"""Run the public CLI entry points against generated images."""

import csv
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import torch
from PIL import Image, ImageDraw

REPOSITORY = Path(__file__).resolve().parents[1]


def test_train_evaluate_predict_end_to_end(tmp_path):
    train = tmp_path / "training images"
    held_out = tmp_path / "held out"
    train.mkdir()
    held_out.mkdir()
    for index in range(12):
        label = index % 2
        image = Image.new("RGB", (40 + index, 50), (200, 180, 140))
        draw = ImageDraw.Draw(image)
        if label == 1:
            draw.rectangle((0, 20, 35, 42), fill=(25, 50, 210))
        path = (train if index < 8 else held_out) / f"{index:06d}_{label}.jpg"
        image.save(path)

    device = os.environ.get("FACE_MASK_SMOKE_DEVICE", "cpu")
    workers = os.environ.get("FACE_MASK_SMOKE_WORKERS", "0")
    env = dict(os.environ, OMP_NUM_THREADS="2", MKL_NUM_THREADS="2")

    def invoke(script, *args):
        result = subprocess.run(
            [sys.executable, str(REPOSITORY / script), *map(str, args),
             "--device", device, "--workers", workers, "--batch-size", "3"],
            cwd=tmp_path, env=env, capture_output=True, text=True, timeout=180,
        )
        assert result.returncode == 0, result.stdout + result.stderr
        return result.stdout

    invoke("model_training.py", "--train-dir", train, "--epochs", "2", "--val-fraction", "0.25")
    checkpoint = tmp_path / "ready_cnn.pkl"
    assert checkpoint.is_file()
    report = json.loads((tmp_path / "runs" / "metrics.json").read_text(encoding="utf-8"))
    digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    assert report.pop("checkpoint_sha256") == digest
    saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert saved._metadata[""]["face_mask_training_report"] == report
    assert report["device"] == device
    assert len(report["history"]) == 2
    best = max(report["history"], key=lambda row: row["validation"]["f1"])
    assert report["best_epoch"] == best["epoch"]
    assert report["best_validation_f1"] == best["validation"]["f1"]
    for row in report["history"]:
        assert row["train"]["samples"] == 6
        assert row["validation"]["samples"] == 2

    metrics = json.loads(invoke("evaluate.py", held_out))
    assert metrics["samples"] == 4
    assert metrics["loss"] >= 0
    assert all(0 <= metrics[key] <= 1 for key in ("accuracy", "f1", "roc_auc"))

    invoke("predict.py", held_out)
    with (tmp_path / "prediction.csv").open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert [row[0] for row in rows] == sorted(path.name for path in held_out.iterdir())
    assert all(len(row) == 2 and row[1] in {"0", "1"} for row in rows)
