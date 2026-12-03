"""Write complete run artifacts before replacing their destination."""

import hashlib
import json
from contextlib import ExitStack, contextmanager, suppress
from pathlib import Path
from tempfile import NamedTemporaryFile

import torch


@contextmanager
def temporary_output(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as handle:
        temporary = Path(handle.name)
    try:
        yield temporary
    finally:
        with suppress(FileNotFoundError):
            temporary.unlink()


@contextmanager
def atomic_output(path):
    with temporary_output(path) as temporary:
        yield temporary
        temporary.replace(path)


@contextmanager
def publication_lock(path):
    lock = path.with_name(f".{path.name}.lock")
    try:
        lock.mkdir()
    except FileExistsError as error:
        raise ValueError(f"Output is locked: {path}. Use a different output path or check {lock}.") from error
    try:
        yield
    finally:
        lock.rmdir()


def publish_training_run(checkpoint, metrics_output, weights, report):
    # PyTorch keeps state-dict metadata outside the tensor keys, so legacy
    # load_state_dict callers can still load this checkpoint strictly.
    weights._metadata[""]["face_mask_training_report"] = report
    with ExitStack() as stack:
        staged_checkpoint = stack.enter_context(temporary_output(checkpoint))
        staged_metrics = stack.enter_context(temporary_output(metrics_output))
        torch.save(weights, staged_checkpoint)
        with staged_checkpoint.open("rb") as handle:
            digest = hashlib.file_digest(handle, "sha256").hexdigest()
        metrics = {**report, "checkpoint_sha256": digest}
        staged_metrics.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n", encoding="utf-8")

        for path in sorted((checkpoint, metrics_output)):
            stack.enter_context(publication_lock(path))
        for path in (checkpoint, metrics_output):
            if path.is_dir():
                raise ValueError(f"Output path is a directory: {path}")
        staged_checkpoint.replace(checkpoint)
        staged_metrics.replace(metrics_output)
