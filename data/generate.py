"""
Dataset generation for SpiderTrace-Decoder.

Pipeline:
1. Generate surface code circuit structure using Stim
2. Filter to H, CNOT, CZ gates only for SpiderTrace
3. Randomly inject X or Z errors on data qubits with probability p
4. Run SpiderTrace propagation
5. Encode final per-qubit Pauli state as feature vector
6. Label = did errors cause a logical flip (parity of X-type errors on logical support)
"""

import argparse
import os

import numpy as np
import stim

from spidertrace.circuit import Gate
from spidertrace.engine import propagate_errors
from spidertrace.error import PauliError

PAULI_ENCODING = {"I": 0.0, "X": 1.0, "Z": 2.0, "Y": 3.0}


def stim_to_spidertrace_gates(stim_circuit) -> list:
    """
    Extract only H, CNOT, CZ instructions from a Stim circuit.
    Skip: DEPOLARIZE1, TICK, MEASURE, RESET, DETECTOR,
          OBSERVABLE_INCLUDE, X_ERROR, and any other non-unitary instruction.

    Stim instruction targets are accessed via instruction.targets_copy().
    Each target has a .value attribute giving the qubit index.
    For 2-qubit gates, targets come in pairs: [ctrl, tgt, ctrl, tgt, ...]
    """
    gates = []
    for instruction in stim_circuit:
        name = instruction.name
        if name == "H":
            for target in instruction.targets_copy():
                gates.append(Gate("H", (target.value,)))
        elif name == "CX":
            targets = instruction.targets_copy()
            for i in range(0, len(targets), 2):
                ctrl = targets[i].value
                tgt = targets[i + 1].value
                gates.append(Gate("CNOT", (ctrl, tgt)))
        elif name == "CZ":
            targets = instruction.targets_copy()
            for i in range(0, len(targets), 2):
                ctrl = targets[i].value
                tgt = targets[i + 1].value
                gates.append(Gate("CZ", (ctrl, tgt)))
        # all other instructions (DEPOLARIZE1, TICK, MEASURE, RESET,
        # DETECTOR, OBSERVABLE_INCLUDE, X_ERROR, etc.) are skipped
    return gates


def inject_errors(n_data_qubits: int, p: float) -> list:
    """
    For each data qubit independently, inject an error with probability p.
    Error type chosen uniformly from ["X", "Z"].
    Returns list of PauliError objects.
    """
    errors = []
    for q in range(n_data_qubits):
        if np.random.random() < p:
            pauli = np.random.choice(["X", "Z"])
            errors.append(PauliError(qubit=q, type=pauli))
    return errors


def encode_final_state(final_errors: dict, n_qubits: int) -> np.ndarray:
    """
    Encode final Pauli state as float32 feature vector of length n_qubits.
    Encoding: I=0.0, X=1.0, Z=2.0, Y=3.0
    Qubits with no error get 0.0.

    final_errors: dict mapping qubit_index -> pauli_str (from TraceStep.errors_after)
    """
    vec = np.zeros(n_qubits, dtype=np.float32)
    for qubit, pauli in final_errors.items():
        if 0 <= qubit < n_qubits:
            vec[qubit] = PAULI_ENCODING.get(pauli, 0.0)
    return vec


def compute_logical_flip(injected_errors: list, d: int) -> int:
    """
    Determine if injected errors cause a logical X flip.
    For rotated surface code memory X:
    Logical X operator = top row of data qubits: 0, 1, ..., d-1.
    Logical flip = parity of X-type (X or Y) errors on that row.
    Returns 0 or 1.
    """
    top_row = set(range(d))
    count = 0
    for err in injected_errors:
        if err.qubit in top_row and err.type in ("X", "Y"):
            count += 1
    return count % 2


def generate_dataset(d: int, p: float, n_samples: int) -> tuple:
    """
    Generate dataset for distance-d surface code at physical error rate p.

    Returns:
        X: np.ndarray of shape (n_samples, n_qubits), dtype float32
        y: np.ndarray of shape (n_samples,), dtype float32, values in {0, 1}
    """
    circuit = stim.Circuit.generated(
        "surface_code:rotated_memory_x",
        distance=d,
        rounds=1,
        after_clifford_depolarization=0.0,
    )
    gates = stim_to_spidertrace_gates(circuit)

    n_data_qubits = d * d
    n_qubits = 2 * d * d - 1

    X_list = []
    y_list = []
    collected = 0
    attempts = 0

    while collected < n_samples:
        attempts += 1
        try:
            errors = inject_errors(n_data_qubits, p)
            label = compute_logical_flip(errors, d)

            if gates:
                trace = propagate_errors(gates, errors)
                final_state = trace[-1].errors_after
            else:
                final_state = {e.qubit: e.type for e in errors}

            features = encode_final_state(final_state, n_qubits)
            X_list.append(features)
            y_list.append(float(label))
            collected += 1

            if collected % 1000 == 0:
                print(f"  Generated {collected}/{n_samples} samples (d={d}, p={p})")

        except Exception as exc:
            print(f"Warning: skipped sample (attempt {attempts}): {exc}")
            if attempts > n_samples * 10:
                print("Too many failures, stopping early.")
                break

    X = np.stack(X_list, axis=0).astype(np.float32)
    y = np.array(y_list, dtype=np.float32)
    return X, y


def save_dataset(X: np.ndarray, y: np.ndarray, path: str):
    """Save as npz."""
    np.savez_compressed(path, X=X, y=y)


def load_dataset(path: str) -> tuple:
    """Load npz, return (X, y)."""
    data = np.load(path)
    return data["X"], data["y"]


def _main():
    parser = argparse.ArgumentParser(description="Generate SpiderTrace-Decoder datasets")
    parser.add_argument("--distances", nargs="+", type=int, default=[3, 5])
    parser.add_argument(
        "--error_rates", nargs="+", type=float, default=[0.001, 0.005, 0.01, 0.03, 0.05, 0.1]
    )
    parser.add_argument("--n_samples", type=int, default=50000)
    parser.add_argument("--output_dir", type=str, default="data/datasets/")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)

    for d in args.distances:
        for p in args.error_rates:
            print(f"\nGenerating dataset: d={d}, p={p}, n_samples={args.n_samples}")
            X, y = generate_dataset(d, p, args.n_samples)
            path = os.path.join(args.output_dir, f"d{d}_p{p:.4f}")
            save_dataset(X, y, path)
            print(f"  Saved to {path}.npz  (X={X.shape}, y={y.shape}, label_mean={y.mean():.4f})")


if __name__ == "__main__":
    _main()
