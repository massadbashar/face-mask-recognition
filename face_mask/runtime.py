"""Shared CLI options, device selection and reproducibility settings."""

import argparse
import os
import random

import numpy as np
import torch


def positive_int(value):
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    return number


def nonnegative_int(value):
    number = int(value)
    if number < 0:
        raise argparse.ArgumentTypeError("must be nonnegative")
    return number


def add_runtime_options(parser):
    parser.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto")
    parser.add_argument("--batch-size", type=positive_int, default=60)
    parser.add_argument("--workers", type=nonnegative_int, default=0)


def resolve_device(requested):
    if requested == "cpu" or (requested == "auto" and not torch.cuda.is_available()):
        return torch.device("cpu")
    if not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable. Use --device cpu or install a CUDA-enabled PyTorch build.")
    # Check kernel availability as well as device discovery, since a wheel can
    # detect a GPU whose architecture it cannot execute on.
    try:
        torch.zeros(1, device="cuda").add_(1)
        torch.cuda.synchronize()
    except RuntimeError as error:
        raise ValueError(
            "PyTorch could not run on this CUDA device. Check the driver and wheel "
            "compatibility (RTX 5070: CUDA 12.8 build with sm_120), or use --device cpu. "
            f"CUDA error: {error}"
        ) from error
    return torch.device("cuda")


def seed_everything(seed):
    if not 0 <= seed < 2**32:
        raise ValueError("--seed must be between 0 and 4294967295.")
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
