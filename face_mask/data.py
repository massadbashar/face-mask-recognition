"""Flat image folders and the assignment's filename-based label format."""

import random
import re
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from sklearn.model_selection import train_test_split
from torch.utils.data import DataLoader, Dataset, Subset

IMAGE_SIZE = (224, 224)
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
LABELED_FILENAME = re.compile(r"([0-9]{6})_([01])")


class ImageDataset(Dataset):
    def __init__(self, directory: Path, *, labeled: bool):
        if not directory.is_dir():
            raise ValueError(f"Image folder not found: {directory}")
        self.paths = sorted(
            path for path in directory.iterdir()
            if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
        )
        if not self.paths:
            raise ValueError(f"No JPEG or PNG images found in {directory}")
        self.labels = None
        if labeled:
            self.labels = []
            image_ids = set()
            for path in self.paths:
                match = LABELED_FILENAME.fullmatch(path.stem)
                if match is None:
                    raise ValueError(f"Expected a labeled filename like 000001_1.jpg: {path}")
                image_id, label = match.groups()
                if image_id in image_ids:
                    raise ValueError(f"Duplicate image ID {image_id} in {directory}")
                image_ids.add(image_id)
                self.labels.append(int(label))

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        try:
            with Image.open(path, formats=("JPEG", "PNG")) as image:
                rgb = image.convert("RGB").resize(IMAGE_SIZE, Image.Resampling.BILINEAR)
                # The original OpenCV pipeline supplied BGR channels to the CNN.
                bgr = np.asarray(rgb, dtype=np.uint8)[:, :, ::-1].copy()
        except (OSError, ValueError, Image.DecompressionBombError) as error:
            raise ValueError(f"Cannot decode image {path}: {error}") from error
        tensor = torch.from_numpy(bgr).permute(2, 0, 1).contiguous().float().div_(255)
        return tensor, path.name if self.labels is None else self.labels[index]


def split_dataset(dataset: ImageDataset, validation_fraction: float, seed: int):
    labels = dataset.labels
    if labels is None or set(labels) != {0, 1}:
        raise ValueError("Training requires images from both classes.")
    try:
        train, validation = train_test_split(
            range(len(dataset)),
            test_size=validation_fraction,
            random_state=seed,
            stratify=labels,
        )
    except ValueError as error:
        raise ValueError(f"Cannot create stratified splits: {error}") from error
    if any({labels[index] for index in split} != {0, 1} for split in (train, validation)):
        raise ValueError("Each split needs both classes. Adjust --val-fraction or add more images.")
    return Subset(dataset, train), Subset(dataset, validation)


def seed_worker(_worker_id):
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def make_loader(dataset, args, device, *, shuffle=False, seed=0):
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.workers,
        pin_memory=device.type == "cuda",
        worker_init_fn=seed_worker,
        generator=torch.Generator().manual_seed(seed),
    )
