import argparse
import os

import numpy as np
import torch
from data.generate import load_dataset
from decoder.train import load_model

parser = argparse.ArgumentParser()
parser.add_argument("--d", type=int, default=3)
parser.add_argument("--p", type=float, default=0.01)
parser.add_argument("--data_dir", type=str, default="data/datasets/")
parser.add_argument("--weight_dir", type=str, default="decoder/weights/")
args = parser.parse_args()

path = os.path.join(args.data_dir, f"d{args.d}_p{args.p:.4f}.npz")
if not os.path.exists(path):
    raise FileNotFoundError(f"Dataset not found: {path}. Run data/generate.py first.")
X, y = load_dataset(path)

n_qubits = 2 * args.d * args.d - 1
weight_path = os.path.join(args.weight_dir, f"decoder_d{args.d}.pt")
model = load_model(weight_path, n_qubits=n_qubits)
model.eval()

with torch.no_grad():
    logits = model(torch.tensor(X, dtype=torch.float32))
    preds = torch.sigmoid(logits).numpy()

predicted_labels = (preds > 0.5).astype(int)
true_labels = y.astype(int)

print(f"d={args.d}, p={args.p}  [{path}]")
print(f"Total samples:     {len(y)}")
print(f"Actual flips:      {true_labels.sum()}  ({true_labels.mean():.3f})")
print(f"Predicted flips:   {predicted_labels.sum()}  ({predicted_labels.mean():.3f})")
print(f"True positives:    {((predicted_labels == 1) & (true_labels == 1)).sum()}")
print(f"False positives:   {((predicted_labels == 1) & (true_labels == 0)).sum()}")
print(f"False negatives:   {((predicted_labels == 0) & (true_labels == 1)).sum()}")
print(f"True negatives:    {((predicted_labels == 0) & (true_labels == 0)).sum()}")
