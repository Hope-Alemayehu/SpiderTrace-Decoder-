import numpy as np
import pytest
import torch
import torch.nn as nn

from decoder.model import SpiderDecoder
from decoder.train import train


def test_forward_pass_shape():
    model = SpiderDecoder(n_qubits=17)
    x = torch.randn(32, 17)
    out = model(x)
    assert out.shape == (32,), f"Expected (32,), got {out.shape}"


def test_sigmoid_output_in_zero_one():
    model = SpiderDecoder(n_qubits=17)
    x = torch.randn(100, 17)
    probs = torch.sigmoid(model(x))
    assert probs.min().item() >= 0.0
    assert probs.max().item() <= 1.0


def test_trains_on_trivial_data():
    np.random.seed(0)
    torch.manual_seed(0)
    n_qubits = 17
    n = 500
    X = np.random.randn(n, n_qubits).astype(np.float32)
    y = (X[:, 0] > 0).astype(np.float32)

    history = train(
        X,
        y,
        n_qubits=n_qubits,
        hidden=64,
        epochs=10,
        batch_size=64,
        lr=1e-2,
        val_split=0.2,
        save_path="/tmp/test_spider_decoder.pt",
    )

    assert len(history["train_loss"]) == 10
    assert len(history["val_loss"]) == 10
    assert len(history["val_acc"]) == 10
    assert history["train_loss"][-1] < history["train_loss"][0], (
        "Loss should decrease: "
        f"first={history['train_loss'][0]:.4f}, last={history['train_loss'][-1]:.4f}"
    )
