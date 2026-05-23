"""
Training loop for SpiderDecoder.
"""

import argparse
import os

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from decoder.model import SpiderDecoder
from data.generate import load_dataset

np.random.seed(42)
torch.manual_seed(42)


def train(
    X: np.ndarray,
    y: np.ndarray,
    n_qubits: int,
    hidden: int = 128,
    epochs: int = 50,
    batch_size: int = 256,
    lr: float = 1e-3,
    val_split: float = 0.1,
    save_path: str = "decoder.pt",
) -> dict:
    """
    Train SpiderDecoder on dataset (X, y).

    - Split into train/val using val_split
    - Use Adam optimiser, BCEWithLogitsLoss with pos_weight from training labels
    - Print epoch, train_loss, val_loss, val_accuracy every epoch
    - Save best model (lowest val_loss) to save_path
    - Return history dict: {train_loss, val_loss, val_acc} lists
    """
    n = len(X)
    n_val = max(1, int(n * val_split))
    idx = np.random.permutation(n)
    val_idx, train_idx = idx[:n_val], idx[n_val:]

    X_train = torch.tensor(X[train_idx], dtype=torch.float32)
    y_train = torch.tensor(y[train_idx], dtype=torch.float32)
    X_val = torch.tensor(X[val_idx], dtype=torch.float32)
    y_val = torch.tensor(y[val_idx], dtype=torch.float32)

    train_loader = DataLoader(
        TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True
    )

    n_pos = y_train.sum().item()
    n_neg = len(y_train) - n_pos
    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32)

    model = SpiderDecoder(n_qubits=n_qubits, hidden=hidden)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    history = {"train_loss": [], "val_loss": [], "val_acc": []}
    best_val_loss = float("inf")

    for epoch in range(1, epochs + 1):
        model.train()
        train_losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            pred = model(xb)
            loss = criterion(pred, yb)
            loss.backward()
            optimizer.step()
            train_losses.append(loss.item())

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val)
            val_loss = criterion(val_logits, y_val).item()
            val_acc = ((torch.sigmoid(val_logits) >= 0.5).float() == y_val).float().mean().item()

        train_loss = float(np.mean(train_losses))
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        print(
            f"Epoch {epoch:3d}/{epochs}  "
            f"train_loss={train_loss:.4f}  "
            f"val_loss={val_loss:.4f}  "
            f"val_acc={val_acc:.4f}"
        )

        if val_loss < best_val_loss:
            best_val_loss = val_loss
            os.makedirs(os.path.dirname(save_path) if os.path.dirname(save_path) else ".", exist_ok=True)
            torch.save({"model_state": model.state_dict(), "n_qubits": n_qubits, "hidden": hidden}, save_path)

    return history


def load_model(path: str, n_qubits: int, hidden: int = 128) -> SpiderDecoder:
    """Load saved model weights."""
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SpiderDecoder(n_qubits=n_qubits, hidden=hidden)
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model


def _main():
    parser = argparse.ArgumentParser(description="Train SpiderDecoder")
    parser.add_argument("--data_dir", type=str, default="data/datasets/")
    parser.add_argument("--distances", nargs="+", type=int, default=[3, 5])
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--hidden", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--output_dir", type=str, default="decoder/weights/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    error_rates = [0.001, 0.005, 0.01, 0.03, 0.05, 0.1]

    for d in args.distances:
        n_qubits = 2 * d * d - 1
        X_all, y_all = [], []
        for p in error_rates:
            path = os.path.join(args.data_dir, f"d{d}_p{p:.4f}.npz")
            if not os.path.exists(path):
                print(f"Dataset not found: {path}, skipping p={p}")
                continue
            X, y = load_dataset(path)
            X_all.append(X)
            y_all.append(y)
            print(f"Loaded d={d}, p={p}: {X.shape}")

        if not X_all:
            print(f"No datasets found for d={d}, skipping.")
            continue

        X_combined = np.concatenate(X_all, axis=0)
        y_combined = np.concatenate(y_all, axis=0)
        print(f"\nTraining d={d}: {X_combined.shape[0]} total samples, {n_qubits} features")

        save_path = os.path.join(args.output_dir, f"decoder_d{d}.pt")
        train(
            X_combined,
            y_combined,
            n_qubits=n_qubits,
            hidden=args.hidden,
            epochs=args.epochs,
            batch_size=args.batch_size,
            lr=args.lr,
            save_path=save_path,
        )
        print(f"Saved model to {save_path}")


if __name__ == "__main__":
    _main()
