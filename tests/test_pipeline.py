import csv
import hashlib
import json
from argparse import Namespace
from pathlib import Path

import numpy as np
import pytest
import torch
from PIL import Image
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset

import model_training
import predict
from face_mask.artifacts import publication_lock, publish_training_run
from face_mask.data import ImageDataset, split_dataset
from face_mask.engine import run_epoch, summarize
from face_mask.model import CNN, load_model


def test_metrics_use_mask_as_positive_and_rank_by_score():
    labels = np.array([1, 0, 1, 0])
    scores = np.array([0.9, 0.8, 0.6, 0.4])
    results = summarize(labels, np.log(np.column_stack((1 - scores, scores))), 0.75)
    assert results == {
        "loss": 0.75, "accuracy": 0.75, "f1": 0.8, "roc_auc": 0.75, "samples": 4,
    }
    assert summarize(np.zeros(2), np.array([[0.0, -10.0]] * 2), 0.0)["roc_auc"] is None


def test_epoch_restores_training_mode_and_weights_loss_by_sample():
    class Spy(nn.Sequential):
        def forward(self, images):
            seen.append((self.training, torch.is_grad_enabled()))
            return super().forward(images)

    seen = []
    model = Spy(nn.Linear(2, 2, bias=False), nn.LogSoftmax(dim=1))
    with torch.no_grad():
        model[0].weight.copy_(torch.eye(2))
    images = torch.tensor([[2.0, 0.0], [0.0, 2.0], [5.0, 0.0]])
    labels = torch.tensor([0, 1, 1])
    loader = DataLoader(TensorDataset(images, labels), batch_size=2)
    optimizer = torch.optim.SGD(model.parameters(), lr=0)
    device = torch.device("cpu")
    expected_loss = F.nll_loss(F.log_softmax(images, dim=1), labels).item()

    for optimizer_for_epoch in (optimizer, None, optimizer):
        assert run_epoch(model, loader, device, optimizer_for_epoch)["loss"] == pytest.approx(expected_loss)
    assert seen == [(True, True)] * 2 + [(False, False)] * 2 + [(True, True)] * 2


def test_split_is_seeded_stratified_and_disjoint(tmp_path):
    for index in range(20):
        (tmp_path / f"{index:06d}_{index % 2}.jpg").touch()
    dataset = ImageDataset(tmp_path, labeled=True)
    train, val = split_dataset(dataset, 0.2, 42)
    repeated_train, repeated_val = split_dataset(dataset, 0.2, 42)
    assert train.indices == repeated_train.indices
    assert val.indices == repeated_val.indices
    assert set(train.indices).isdisjoint(val.indices)
    assert sorted(train.indices + val.indices) == list(range(20))
    assert [dataset.labels[index] for index in val.indices].count(1) == 2


def test_invalid_label_and_corrupt_image_report_the_filename(tmp_path):
    image = tmp_path / "unlabeled.png"
    image.write_bytes(b"not an image")
    with pytest.raises(ValueError, match="unlabeled.png"):
        ImageDataset(tmp_path, labeled=True)
    dataset = ImageDataset(tmp_path, labeled=False)
    with pytest.raises(ValueError, match="Cannot decode image .*unlabeled.png"):
        dataset[0]


def test_image_decoder_rejects_other_formats_with_a_supported_extension(tmp_path):
    image = tmp_path / "000001_1.jpg"
    Image.new("RGB", (8, 8)).save(image, format="BMP")
    dataset = ImageDataset(tmp_path, labeled=True)
    with pytest.raises(ValueError, match="Cannot decode image .*000001_1.jpg"):
        dataset[0]


@pytest.mark.parametrize("output_name", ["checkpoint", "metrics_output"])
def test_training_does_not_overwrite_inputs(tmp_path, output_name):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    image = train_dir / "000001_1.jpg"
    contents = b"input"
    image.write_bytes(contents)
    args = Namespace(
        train_dir=train_dir, checkpoint=tmp_path / "best.pkl",
        metrics_output=tmp_path / "metrics.json", val_fraction=0.2, learning_rate=0.001,
    )
    setattr(args, output_name, image)
    with pytest.raises(ValueError, match="must not overwrite an input image"):
        model_training.train(args)
    assert image.read_bytes() == contents


def test_predictions_keep_filenames_through_batches(monkeypatch, tmp_path):
    class ColorClassifier(nn.Module):
        def forward(self, images):
            blue = images[:, 0].mean(dim=(1, 2))
            return torch.stack((1 - blue, blue), dim=1)

    expected = {"z-mask.png": 1, "a, face.png": 0, "q.png": 0, "b.png": 1, "n.png": 1}
    for name, label in expected.items():
        Image.new("RGB", (8, 8), (0, 0, 255 * label)).save(tmp_path / name)
    (tmp_path / "notes.txt").touch()
    monkeypatch.setattr(predict, "load_model", lambda *_: ColorClassifier())
    output = tmp_path / "predictions.csv"
    predict.predict(Namespace(
        device="cpu", input_folder=tmp_path, output=output,
        checkpoint=Path("unused.pkl"), batch_size=2, workers=0,
    ))
    with output.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.reader(handle))
    assert rows == [[name, str(expected[name])] for name in sorted(expected)]


def test_legacy_checkpoint_keys_load_strictly(tmp_path):
    original = CNN().eval()
    assert original.fc.in_features == 8 * 8 * 392
    checkpoint = tmp_path / "legacy.pkl"
    torch.save(original.state_dict(), checkpoint)
    restored = load_model(checkpoint, torch.device("cpu"))
    assert not restored.training
    inputs = torch.rand(1, 3, 224, 224)
    with torch.inference_mode():
        torch.testing.assert_close(restored(inputs), original(inputs), rtol=0, atol=0)
    torch.save({"fc.weight": torch.empty(2, 5)}, checkpoint)
    with pytest.raises(ValueError, match="incompatible"):
        load_model(checkpoint, torch.device("cpu"))


def test_best_checkpoint_keeps_earliest_highest_validation_f1(monkeypatch, tmp_path):
    train_dir = tmp_path / "train"
    train_dir.mkdir()
    for index in range(8):
        (train_dir / f"{index:06d}_{index % 2}.jpg").touch()
    scores = iter((0.8, 0.8, 0.2))
    model = nn.Linear(1, 1, bias=False)
    initial = model.weight.detach().clone()

    def fake_epoch(model, loader, device, optimizer=None):
        if optimizer is not None:
            with torch.no_grad():
                model.weight.add_(1)
            return {"f1": 1.0}
        return {"f1": next(scores)}

    monkeypatch.setattr(model_training, "CNN", lambda: model)
    monkeypatch.setattr(model_training, "run_epoch", fake_epoch)
    checkpoint = tmp_path / "best.pkl"
    model_training.train(Namespace(
        device="cpu", train_dir=train_dir, checkpoint=checkpoint, metrics_output=tmp_path / "run.json",
        val_fraction=0.25, learning_rate=0.001, seed=42, batch_size=2, workers=0, epochs=3,
    ))
    weights = torch.load(checkpoint, weights_only=True)["weight"]
    torch.testing.assert_close(weights, initial + 1)


def test_artifact_publication_leaves_the_previous_run_when_an_output_is_locked(tmp_path):
    checkpoint = tmp_path / "best.pkl"
    metrics = tmp_path / "metrics.json"
    model = nn.Linear(1, 1)
    publish_training_run(checkpoint, metrics, model.state_dict(), {"seed": 1})
    previous_checkpoint = checkpoint.read_bytes()
    previous_metrics = metrics.read_bytes()

    with publication_lock(metrics):
        with pytest.raises(ValueError, match="Output is locked"):
            publish_training_run(checkpoint, metrics, model.state_dict(), {"seed": 2})

    assert checkpoint.read_bytes() == previous_checkpoint
    assert metrics.read_bytes() == previous_metrics
    assert sorted(tmp_path.iterdir()) == sorted((checkpoint, metrics))
    publish_training_run(checkpoint, metrics, model.state_dict(), {"seed": 2})
    assert json.loads(metrics.read_text(encoding="utf-8"))["seed"] == 2


def test_checkpoint_report_survives_a_failed_metrics_replacement(monkeypatch, tmp_path):
    checkpoint = tmp_path / "best.pkl"
    metrics = tmp_path / "metrics.json"
    model = nn.Linear(1, 1)
    publish_training_run(checkpoint, metrics, model.state_dict(), {"seed": 1})
    replace = Path.replace

    def fail_metrics_replacement(path, target):
        if target == metrics:
            raise OSError("metrics destination unavailable")
        return replace(path, target)

    monkeypatch.setattr(Path, "replace", fail_metrics_replacement)
    with pytest.raises(OSError, match="metrics destination unavailable"):
        publish_training_run(checkpoint, metrics, model.state_dict(), {"seed": 2})

    weights = torch.load(checkpoint, weights_only=True)
    model.load_state_dict(weights, strict=True)
    assert weights._metadata[""]["face_mask_training_report"] == {"seed": 2}
    previous_report = json.loads(metrics.read_text(encoding="utf-8"))
    assert previous_report["checkpoint_sha256"] != hashlib.sha256(checkpoint.read_bytes()).hexdigest()
