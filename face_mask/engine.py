"""Epoch execution and binary metrics with class 1 as positive."""

import numpy as np
import torch
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from torch.nn import functional as F


def summarize(labels, log_probabilities, mean_loss):
    predictions = log_probabilities.argmax(axis=1)
    # Log probability preserves the score ranking and avoids underflow from exp.
    auc = roc_auc_score(labels, log_probabilities[:, 1]) if np.unique(labels).size == 2 else None
    return {
        "loss": float(mean_loss),
        "accuracy": float(accuracy_score(labels, predictions)),
        "f1": float(f1_score(labels, predictions, pos_label=1, zero_division=0)),
        "roc_auc": float(auc) if auc is not None else None,
        "samples": int(labels.size),
    }


def run_epoch(model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    loss_sum = 0.0
    collected_labels = []
    collected_outputs = []
    context = torch.enable_grad if training else torch.inference_mode
    with context():
        for images, labels in loader:
            images = images.to(device, non_blocking=True)
            targets = labels.to(device, non_blocking=True)
            if training:
                optimizer.zero_grad(set_to_none=True)
            outputs = model(images)
            loss = F.nll_loss(outputs, targets)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.detach().item() * labels.numel()
            collected_labels.append(labels)
            collected_outputs.append(outputs.detach().cpu())
    labels = torch.cat(collected_labels).numpy()
    outputs = torch.cat(collected_outputs).numpy()
    return summarize(labels, outputs, loss_sum / labels.size)
