# SpiderTrace-Decoder

Neural surface code decoder trained on ZX error propagation traces.
Extends [SpiderTrace](https://github.com/Hope-Alemayehu/SpiderTrace).

## Motivation

Standard decoders — including minimum-weight perfect matching (MWPM) — receive a flat binary syndrome vector: which ancilla qubits fired. This representation discards the *causal structure* of how errors actually moved through the circuit. Two different error configurations can produce identical syndromes via different propagation paths, yet standard decoders have no way to distinguish them.

SpiderTrace-Decoder changes the input representation. Instead of raw syndrome bits, it feeds the decoder the **per-qubit Pauli state** after errors have been propagated through the circuit's ZX structure using SpiderTrace's engine. The ZX rewriting rules trace exactly how a Pauli error on one qubit becomes correlated errors on other qubits as it passes through Hadamards, CNOTs, and CZ gates. This per-qubit state encodes *causal* information — which error paths were taken, how errors combined at multi-qubit gates — that raw syndrome bits permanently discard. The decoder therefore sees circuit-structure-aware features rather than just measurement outcomes.

## How it works

```text
Physical error (rate p)
        ↓
  SpiderTrace propagation
  (ZX rewriting rules)
        ↓
  Per-qubit Pauli state
  [I, I, X, Z, I, Y, ...]
        ↓
  MLP (SpiderDecoder)
        ↓
  P(logical flip)
```

1. **Circuit extraction**: A rotated surface code memory-X circuit is generated with Stim. Only the unitary gates (H, CX, CZ) are extracted for SpiderTrace.
2. **Error injection**: X or Z errors are injected independently on each data qubit with physical probability *p*.
3. **ZX propagation**: SpiderTrace propagates the injected errors through the circuit using Pauli conjugation rules, tracking how each error evolves qubit by qubit.
4. **Feature encoding**: The final per-qubit Pauli state is encoded as a float vector (I→0, X→1, Z→2, Y→3).
5. **Decoding**: A two-hidden-layer MLP (`SpiderDecoder`) classifies the feature vector as logical flip (1) or not (0).

## Results

### What the model learns

At p=0.01 (d=3), the decoder achieves perfect recall on held-out data with
zero false negatives. The `pos_weight` term in `BCEWithLogitsLoss` is critical:
without it the model collapses to always predicting "no flip" and reports
misleading ~99% accuracy at low error rates.

### Threshold plots

![d=3 threshold](results/threshold_d3.png)

![d=5 threshold](results/threshold_d5.png)

![Combined](results/threshold_combined.png)

> **Note — noiseless syndrome regime.** SpiderDecoder is trained and evaluated
> on circuits with no measurement noise (`after_clifford_depolarization=0`),
> while the MWPM baseline uses the full noisy circuit (`rounds=d`,
> `after_clifford_depolarization=p`). This is an intentional asymmetry: the
> purpose of this experiment is to isolate whether ZX propagation features
> carry decodable signal, not to claim a fair head-to-head. A fair comparison
> requires adding measurement noise to the SpiderDecoder pipeline (see
> Limitations).

### Numerical results

**d=3** (17 qubits, 50 000 training samples per error rate)

| p | SpiderDecoder LER | MWPM LER | Precision | Recall |
| --- | :-----------------: | :--------: | :---------: | :------: |
| 0.001 | <1e-5 | 0.0001 | 1.000 | 1.000 |
| 0.005 | <1e-5 | 0.0057 | 1.000 | 1.000 |
| 0.010 | <1e-5 | 0.0223 | 1.000 | 1.000 |
| 0.030 | <1e-5 | 0.1371 | 1.000 | 1.000 |
| 0.050 | <1e-5 | 0.2680 | 1.000 | 1.000 |
| 0.100 | 0.0002 | 0.4509 | 0.999 | 1.000 |

**d=5** (49 qubits, 50 000 training samples per error rate)

| p | SpiderDecoder LER | MWPM LER | Precision | Recall |
| --- | :-----------------: | :--------: | :---------: | :------: |
| 0.001 | <1e-5 | <1e-5 | 1.000 | 1.000 |
| 0.005 | <1e-5 | 0.0054 | 1.000 | 1.000 |
| 0.010 | <1e-5 | 0.0323 | 1.000 | 1.000 |
| 0.030 | 0.0003 | 0.3181 | 0.996 | 1.000 |
| 0.050 | 0.0010 | 0.4745 | 0.991 | 1.000 |
| 0.100 | 0.0065 | 0.4958 | 0.970 | 1.000 |

LER values below 1e-5 are reported as `<1e-5`; on log-scale plots they sit on
the plot floor line.

### Where SpiderDecoder struggles

Recall stays at 1.000 across all tested error rates in the noiseless regime —
the model never misses a logical flip when syndromes are perfect. The pressure
instead shows up in **precision**: at p=0.1 (d=5) it drops to 0.970, meaning
3% of predicted flips are false alarms. This is the expected failure mode for
an MLP in a high-noise setting: it becomes increasingly conservative and flags
marginal cases it is uncertain about.

The more important open question is what happens when measurement noise is
added. MWPM degrades gracefully because it models both data and measurement
errors jointly. SpiderDecoder currently has no representation of measurement
errors at all — adding them to the feature pipeline (propagating through
ancilla readout errors) is the next step before a fair comparison is possible.

## Installation

```bash
git clone https://github.com/Hope-Alemayehu/SpiderTrace-Decoder
cd SpiderTrace-Decoder
pip install -r requirements.txt
```

Python 3.9+ is required. PyTorch CPU is sufficient for training at the scales used here.

## Usage

**Run everything end-to-end:**

```bash
chmod +x reproduce.sh
./reproduce.sh
```

**Step by step:**

```bash
# Generate datasets
python -m data.generate --distances 3 5 --error_rates 0.001 0.005 0.01 0.03 0.05 0.1 \
    --n_samples 50000 --output_dir data/datasets/

# Train decoders
python -m decoder.train --data_dir data/datasets/ --distances 3 5 \
    --epochs 50 --output_dir decoder/weights/

# Benchmark and plot
python -m decoder.evaluate --weight_dir decoder/weights/ --output_dir results/
```

**Run tests:**

```bash
python -m pytest tests/ -v
```

**Use the API directly:**

```python
from data.generate import generate_dataset, load_dataset
from decoder.train import load_model
import torch

# Load trained model
model = load_model("decoder/weights/decoder_d3.pt", n_qubits=17)

# Generate a small test set
X, y = generate_dataset(d=3, p=0.01, n_samples=200)
preds = (model(torch.tensor(X)) >= 0.5).float().numpy()
```

## Limitations and future work

- **Gate coverage**: SpiderTrace currently handles H, CNOT, and CZ only. A realistic circuit noise model includes depolarising noise on all Clifford gates, which requires extending SpiderTrace to support SWAP, S, T, and Pauli gates before the features can capture the full error dynamics.

- **MLP independence assumption**: The MLP treats each qubit's Pauli label as an independent feature. A graph neural network (GNN) operating on the ZX graph topology would capture spatial correlations between neighbouring qubits — errors that share a boundary propagate coherently, and an MLP cannot model this.

- **Single-round circuits**: Datasets are generated from 1-round syndrome extraction circuits. Real QEC experiments use *d* rounds; the temporal correlations between rounds represent additional structure that ZX propagation can in principle capture.

- **Future direction — compilation-aware decoding**: If ZX rewriting is used to *optimise* syndrome extraction circuits (minimising gate count via the ZX calculus), the resulting propagation traces have different statistical properties than naive circuits. An interesting open question is whether decoders trained on optimised-circuit traces generalise better, connecting fault-tolerant circuit compilation directly to decoding performance.
