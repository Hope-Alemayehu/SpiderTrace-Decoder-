import numpy as np
import pytest
import stim

from data.generate import (
    compute_logical_flip,
    encode_final_state,
    generate_dataset,
    stim_to_spidertrace_gates,
)
from spidertrace.circuit import Gate
from spidertrace.error import PauliError


def test_stim_to_spidertrace_gates_filters_non_unitary():
    circuit = stim.Circuit("""
        H 0
        CNOT 0 1
        CZ 0 1
        DEPOLARIZE1(0.01) 0
        TICK
        M 0 1
        R 0
        DETECTOR rec[-1]
        OBSERVABLE_INCLUDE(0) rec[-1]
        X_ERROR(0.01) 0
    """)
    gates = stim_to_spidertrace_gates(circuit)
    names = [g.name for g in gates]
    assert "H" in names
    assert "CNOT" in names
    assert "CZ" in names
    for name in names:
        assert name in ("H", "CNOT", "CZ"), f"Unexpected gate: {name}"


def test_stim_to_spidertrace_gates_cx_maps_to_cnot():
    circuit = stim.Circuit("CX 0 1 2 3")
    gates = stim_to_spidertrace_gates(circuit)
    assert all(g.name == "CNOT" for g in gates)
    assert gates[0].qubits == (0, 1)
    assert gates[1].qubits == (2, 3)


def test_encode_final_state_correct_encoding():
    final_errors = {0: "X", 1: "Z", 2: "Y", 4: "X"}
    vec = encode_final_state(final_errors, n_qubits=6)
    assert vec[0] == pytest.approx(1.0)  # X
    assert vec[1] == pytest.approx(2.0)  # Z
    assert vec[2] == pytest.approx(3.0)  # Y
    assert vec[3] == pytest.approx(0.0)  # I
    assert vec[4] == pytest.approx(1.0)  # X
    assert vec[5] == pytest.approx(0.0)  # I
    assert vec.dtype == np.float32


def test_compute_logical_flip_single_x_on_top_row():
    # One X on qubit 0 (d=3 top row: 0,1,2) → parity 1
    errors = [PauliError(qubit=0, type="X")]
    assert compute_logical_flip(errors, d=3) == 1


def test_compute_logical_flip_two_x_on_top_row():
    # Two X errors on top row → even parity → 0
    errors = [PauliError(qubit=0, type="X"), PauliError(qubit=1, type="X")]
    assert compute_logical_flip(errors, d=3) == 0


def test_compute_logical_flip_y_counts_as_x():
    # Y error on top row qubit counts as X-type
    errors = [PauliError(qubit=2, type="Y")]
    assert compute_logical_flip(errors, d=3) == 1


def test_compute_logical_flip_z_does_not_count():
    # Z error does not contribute to logical X flip
    errors = [PauliError(qubit=0, type="Z")]
    assert compute_logical_flip(errors, d=3) == 0


def test_compute_logical_flip_error_outside_top_row():
    # X on qubit 3 (not in top row for d=3) → no flip
    errors = [PauliError(qubit=3, type="X")]
    assert compute_logical_flip(errors, d=3) == 0


def test_generate_dataset_shape():
    d = 3
    n_samples = 100
    n_qubits = 2 * d * d - 1  # 17
    X, y = generate_dataset(d=d, p=0.01, n_samples=n_samples)
    assert X.shape == (n_samples, n_qubits), f"Expected ({n_samples}, {n_qubits}), got {X.shape}"
    assert y.shape == (n_samples,), f"Expected ({n_samples},), got {y.shape}"
    assert X.dtype == np.float32
    assert y.dtype == np.float32
    assert set(y).issubset({0.0, 1.0})
