# Face Mask Recognition

A PyTorch image classifier that predicts whether a mask is worn correctly in a face image. This repository restores a 2022 academic project and its original custom CNN. It includes a reproducible training pipeline, held-out evaluation, and batch inference with the original CSV interface.

## Results

**Restored run on the Kaggle dataset.** The restored CNN achieved **94.41% accuracy (1,369 of 1,450 correct)** and **94.23% F1** on the held-out Kaggle test split. These results are specifically from the Kaggle images. Class `1` in this dataset means *with mask*. The checkpoint was selected at epoch 15 by validation F1, which reached 94.91%. [Face Mask Detection Dataset by Omkar Gurav](https://www.kaggle.com/datasets/omkargurav/face-mask-dataset?resource=download)

| Kaggle held-out test metric | Result |
| --- | ---: |
| Accuracy | 94.41% |
| F1 (with-mask class) | 94.23% |
| ROC-AUC | 0.9857 |
| Mean negative log-likelihood | 0.1976 |
| Images | 1,450 |

**Original 2022 course dataset.** The original experiments reportedly reached **97–98% on the course validation set**. The original run logs and metric definition are unavailable in this repository, so these figures are recorded as historical validation results. The course dataset used *correctly worn mask* as its positive label. The datasets, label definitions, and evaluation splits differ, so the two figures do not support a direct performance comparison.

## Model

The CNN takes a `3 × 224 × 224` image and applies four convolutional blocks with 16, 32, 64, and 128 output channels. Each block uses a padded `5 × 5` convolution, batch normalization, ReLU, and `2 × 2` max pooling. The classifier flattens the resulting `128 × 14 × 14` features, applies dropout (`p=0.5`), and returns two log probabilities through a linear layer and log-softmax. Training uses negative log-likelihood and Adam.

Shared preprocessing uses Pillow to decode images and resize them bilinearly. The tensor retains the original BGR channel order and `[0, 1]` scale. The original OpenCV decoder and resizer can produce different pixels, so legacy checkpoint outputs can differ even though the architecture and state-dict keys are compatible.

## Setup

Use Python 3.12 on Windows or Linux. Create an environment with `python -m venv .venv` and activate it with `.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` in Bash.

Install the CPU build and the project dependencies:

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements-dev.txt
```

For an NVIDIA RTX 5070, install the [PyTorch CUDA 12.8 build](https://pytorch.org/get-started/previous-versions/#v2100) in place of the CPU build, using an up-to-date NVIDIA driver:

```sh
python -m pip install torch==2.10.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements-dev.txt
python -c "import torch; print(torch.__version__, torch.cuda.get_arch_list()); print(torch.zeros(1, device='cuda'))"
```

Use `--device cpu` or `--device cuda` to select a device explicitly. The default, `auto`, uses CUDA when PyTorch detects it and otherwise uses CPU. Lower `--batch-size` if GPU memory is limited. The default of zero data workers works on both platforms. Use `--workers` to opt into multiprocessing.

## Data

Keep the extracted datasets in external folders, such as locally synced OneDrive directories. Ensure the images are available offline before starting a run. Point each command at a flat image folder. Training and evaluation read the label from filenames such as `000001_0.jpg` and `000002_1.jpg`. Class `1` is the positive class. The course dataset labels correctly worn masks as class `1`, and the Kaggle dataset labels images in `with_mask` as class `1`. Class `0` is the negative class for the chosen dataset. Prediction also accepts unlabeled JPEG and PNG filenames.

The synthetic test suite needs no dataset download. For a full run, sync only the two dataset archives and extract them once to a local SSD outside the repository and OneDrive sync folder. This lets each epoch read local files without triggering cloud downloads.

## Train, evaluate, and predict

Run these commands from the repository root. Replace the quoted paths with your locally available folders.

```sh
python model_training.py --train-dir "/path/to/train" --device auto --seed 42
python evaluate.py "/path/to/test" --checkpoint ready_cnn.pkl --device auto
python predict.py "/path/to/test"
```

- **Training** creates a seeded, stratified 80/20 split within the training folder. Adjust it with `--val-fraction`. The training CLI prints per-epoch metrics and, after the run, saves them to `runs/metrics.json`. It saves the state dict with the highest validation F1 to `ready_cnn.pkl`, keeping the earlier checkpoint on a tie. The JSON records the checkpoint's SHA-256, and the checkpoint also contains the run report in its state-dict metadata. If publication is interrupted between file replacements, the checkpoint metadata gives the matching report. Use distinct `--checkpoint` and `--metrics-output` destinations for concurrent runs.
- **Evaluation** loads the selected checkpoint and prints JSON containing sample-weighted mean loss, accuracy, F1 for class `1`, ROC-AUC ranked by the class `1` score, and sample count. ROC-AUC is `null` for a folder with only one class. Use the held-out test folder after training.
- **Prediction** writes `prediction.csv` in the working directory by default. Each row contains the original basename and predicted label in filename order. Use `--output` to choose a different CSV path and `--checkpoint` to select weights.

```csv
000001_0.jpg,0
000002_1.jpg,1
```

The seed covers the split, model initialization, batch ordering, and worker RNGs. PyTorch deterministic algorithms are enabled during training. Reproduce a run with the same inputs, arguments, and software and hardware environment. Metric values and weights can differ across platforms or PyTorch builds.

## Tests

```sh
python -m pytest -q
```

The synthetic smoke test generates its own images and exercises training, best-checkpoint saving, held-out evaluation, and CSV export through the public CLI. GitHub Actions is configured to run the suite on Windows and Linux using CPU wheels.

To run the smoke test on a CUDA machine from PowerShell:

```powershell
$env:FACE_MASK_SMOKE_DEVICE = "cuda"
$env:FACE_MASK_SMOKE_WORKERS = "1"
python -m pytest -q tests/test_smoke.py
```

The datasets stay external, and training generates the weights. Synthetic tests verify the pipeline and CSV contract. The Results section reports the separate real-data Kaggle evaluation.
