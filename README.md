# Image Classifier with CNN (CIFAR-10)

![Language](https://img.shields.io/badge/Language-Python-blue)
![Framework](https://img.shields.io/badge/Framework-PyTorch-orange)
![Tests](https://img.shields.io/badge/Tests-7%20passing-green)
![Accuracy](https://img.shields.io/badge/Accuracy-82.59%25-brightgreen)

CNN-based image classifier trained on CIFAR-10 dataset achieving 82.59% validation accuracy.
Built from scratch using PyTorch with BatchNorm, Dropout, and CosineAnnealing scheduler.

## Model Architecture

    Input (3x32x32)
        |
    Block 1: Conv2d(3->32) -> BN -> ReLU -> Conv2d(32->32) -> BN -> ReLU -> MaxPool -> Dropout
        |
    Block 2: Conv2d(32->64) -> BN -> ReLU -> Conv2d(64->64) -> BN -> ReLU -> MaxPool -> Dropout
        |
    Block 3: Conv2d(64->128) -> BN -> ReLU -> Conv2d(128->128) -> BN -> ReLU -> MaxPool -> Dropout
        |
    Classifier: Linear(2048->512) -> ReLU -> Dropout -> Linear(512->10)
        |
    Output (10 classes)

    Total Parameters: 1,342,122

## Training Results

    Epoch  1/20 | Loss: 1.844 | Train: 31.3% | Val: 47.0%
    Epoch  5/20 | Loss: 1.168 | Train: 58.5% | Val: 67.8%
    Epoch 10/20 | Loss: 0.881 | Train: 69.9% | Val: 77.0%
    Epoch 15/20 | Loss: 0.722 | Train: 75.1% | Val: 81.6%
    Epoch 20/20 | Loss: 0.665 | Train: 77.3% | Val: 82.4%

    Best Validation Accuracy: 82.59%

## Classes

    airplane, automobile, bird, cat, deer, dog, frog, horse, ship, truck

## Quick Start

    git clone https://github.com/0mohamed123/image-classifier-cnn.git
    cd image-classifier-cnn
    pip install torch torchvision

    # Train the model
    cd src
    python train.py

    # Evaluate
    python evaluate.py

    # Run tests
    cd ../tests
    python -m pytest test_model.py -v

## Test Results

    7 passed | 0 failed

    Tests cover: output shape, batch sizes, num classes,
    parameter count, forward pass, gradients, train/eval mode

## Key Design Decisions

- 3 Conv blocks with increasing filters (32, 64, 128)
- BatchNorm after every Conv layer for stable training
- Dropout for regularization (0.25 conv, 0.5 fc)
- Data Augmentation: RandomHorizontalFlip, RandomCrop, ColorJitter
- CosineAnnealing LR scheduler for better convergence
- Adam optimizer with weight decay

## Technologies

- Python 3.12
- PyTorch 2.11
- torchvision (CIFAR-10 dataset)
- pytest (7 tests)