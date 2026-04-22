import sys
sys.path.append('../src')

import torch
import pytest
from model import CNN, count_parameters


def test_output_shape():
    model = CNN(num_classes=10)
    x = torch.randn(4, 3, 32, 32)
    out = model(x)
    assert out.shape == (4, 10)


def test_different_batch_sizes():
    model = CNN(num_classes=10)
    for batch in [1, 8, 32, 64]:
        x = torch.randn(batch, 3, 32, 32)
        out = model(x)
        assert out.shape == (batch, 10)


def test_num_classes():
    for n in [2, 5, 10, 100]:
        model = CNN(num_classes=n)
        x = torch.randn(2, 3, 32, 32)
        out = model(x)
        assert out.shape == (2, n)


def test_parameters_count():
    model = CNN(num_classes=10)
    params = count_parameters(model)
    assert params > 100_000
    assert params < 10_000_000


def test_forward_no_error():
    model = CNN(num_classes=10)
    model.eval()
    x = torch.randn(1, 3, 32, 32)
    with torch.no_grad():
        out = model(x)
    assert out is not None


def test_gradients():
    model = CNN(num_classes=10)
    x = torch.randn(2, 3, 32, 32)
    out = model(x)
    loss = out.sum()
    loss.backward()
    for param in model.parameters():
        assert param.grad is not None


def test_train_eval_mode():
    model = CNN(num_classes=10)
    model.train()
    assert model.training
    model.eval()
    assert not model.training