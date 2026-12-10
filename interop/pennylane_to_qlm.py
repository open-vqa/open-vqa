"""Qiskit versions of PennyLane-style ansatz templates.

These hand-written Qiskit circuits follow the structure of three PennyLane
templates (StronglyEntanglingLayers, BasicEntanglerLayers, RandomLayers) so
they can run on myQLM through ``qat.interop.qiskit.qiskit_to_qlm``. They are
not the exact PennyLane circuits; with backend="pennylane" the real PennyLane
templates run.

To run real PennyLane circuits on myQLM, use
``openvqa.interop.pennylane.pennylane_to_qlm``.
"""
from typing import Tuple, List
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter


def available_templates() -> List[str]:
    """PennyLane-style templates usable as a trainable ansatz."""
    return [
        "StronglyEntanglingLayers",
        "BasicEntanglerLayers",
        "RandomLayers",
    ]


def strongly_entangling_layers_qiskit(n_qubits: int, n_layers: int) -> Tuple[QuantumCircuit, int]:
    qc = QuantumCircuit(n_qubits)
    n_params = 3 * n_qubits * n_layers
    param_idx = 0
    for layer in range(n_layers):
        for q in range(n_qubits):
            # Use three rotation angles per wire
            qc.ry(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
            qc.rz(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
            qc.rx(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
        # Entangling as a chain with wrap-around
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
        if n_qubits > 1:
            qc.cx(n_qubits - 1, 0)
    return qc, n_params


def basic_entangler_layers_qiskit(n_qubits: int, n_layers: int) -> Tuple[QuantumCircuit, int]:
    qc = QuantumCircuit(n_qubits)
    n_params = n_qubits * n_layers
    param_idx = 0
    for layer in range(n_layers):
        for q in range(n_qubits):
            qc.ry(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
        # simple entangling ring
        for q in range(n_qubits - 1):
            qc.cx(q, q + 1)
        if n_qubits > 1:
            qc.cx(n_qubits - 1, 0)
    return qc, n_params


def random_layers_qiskit(n_qubits: int, n_layers: int) -> Tuple[QuantumCircuit, int]:
    qc = QuantumCircuit(n_qubits)
    n_params = 3 * n_qubits * n_layers
    param_idx = 0
    for layer in range(n_layers):
        for q in range(n_qubits):
            qc.rz(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
            qc.ry(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
            qc.rx(Parameter(f'p_{param_idx}'), q)
            param_idx += 1
        for q in range(n_qubits - 1):
            qc.cz(q, q + 1)
    return qc, n_params


def template_to_qiskit(name: str, n_qubits: int, n_layers: int = 1) -> Tuple[QuantumCircuit, int]:
    """Build the Qiskit version of a PennyLane-style ansatz template."""
    key = (name or "").lower()
    if key == "stronglyentanglinglayers":
        return strongly_entangling_layers_qiskit(n_qubits, n_layers)
    if key == "basicentanglerlayers":
        return basic_entangler_layers_qiskit(n_qubits, n_layers)
    if key == "randomlayers":
        return random_layers_qiskit(n_qubits, n_layers)

    # No silent fallback: an unknown name must not become a circuit without parameters
    raise ValueError(f"Unknown PennyLane template {name!r}. Choose from: {available_templates()}")
