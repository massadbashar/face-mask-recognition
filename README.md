# Face Mask Recognition

A PyTorch image classifier that predicts whether a mask is worn correctly in a face image. This repository restores a 2022 academic project and its original custom CNN. It includes a reproducible training pipeline, held-out evaluation, and batch inference with the original CSV interface.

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

Keep the extracted datasets in external folders, such as locally synced OneDrive directories. Ensure the images are available offline before starting a run. Point each command at a flat image folder. Training and evaluation read the label from filenames such as `000001_0.jpg` and `000002_1.jpg`. Class `0` means no correctly worn mask. Class `1` means correctly worn mask and is the positive class. Prediction also accepts unlabeled JPEG and PNG filenames.

## Train, evaluate, and predict

Run these commands from the repository root. Replace the quoted paths with your locally available folders.

```sh
python model_training.py --train-dir "/path/to/train" --device auto --seed 42
python evaluate.py "/path/to/test" --checkpoint ready_cnn.pkl --device auto
python predict.py "/path/to/test"
```

- **Training** creates a seeded, stratified 80/20 split within the training folder. Adjust it with `--val-fraction`. The training CLI prints per-epoch metrics and saves them to `runs/metrics.json`. It saves the state dict with the highest validation F1 to `ready_cnn.pkl`, keeping the earlier checkpoint on a tie. Use `--checkpoint` and `--metrics-output` to set different destinations.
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

The dataset stays external, and training generates the weights. Measure real-data performance by running the evaluation command on the held-out dataset. Synthetic tests verify the pipeline and CSV contract.
