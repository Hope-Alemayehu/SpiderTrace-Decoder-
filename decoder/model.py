"""
MLP decoder trained on SpiderTrace propagation features.
"""

import torch
import torch.nn as nn


class SpiderDecoder(nn.Module):
    """
    Multi-layer perceptron that predicts logical flip probability
    from SpiderTrace's per-qubit Pauli propagation features.

    Input:  (batch, n_qubits) float tensor, values in {0,1,2,3}
    Output: (batch,) float tensor — raw logits (use sigmoid for probabilities)
    """

    def __init__(self, n_qubits: int, hidden: int = 128, dropout: float = 0.2):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_qubits, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)
