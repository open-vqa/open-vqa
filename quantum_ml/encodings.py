"""Data encodings for quantum machine learning.

A data encoding (a Qiskit *feature map* or a PennyLane *embedding*) turns a
classical input vector x into a quantum state. It is the first part of a
quantum kernel, a quantum neural network (QNN) or a variational classifier,
where x changes from one sample to the next and only the circuit that follows
the encoding is trained.

VQE and QAOA do not use encodings: they have no input data, because the
Hamiltonian (or the graph) is the problem.

Three functions:

- ``feature_map(name, n_features)``: a Qiskit feature map whose data
  parameters are left unbound, for a Qiskit QNN that binds x per sample.
- ``encode(name, x)``: the same circuit with x bound and fully decomposed, so
  it can be simulated directly or converted with ``qat.interop.qiskit.qiskit_to_qlm``
  and run on myQLM (for example to compute a kernel).
- ``embed(name, x, wires)``: apply a PennyLane embedding inside a QNode.

In every case the data x is required, and it is never a trainable parameter.
"""

from typing import Sequence

import numpy as np
import pennylane as qml
from qiskit import QuantumCircuit

QISKIT_FEATURE_MAPS = ("PauliFeatureMap", "ZZFeatureMap", "ZFeatureMap")
PENNYLANE_EMBEDDINGS = ("AngleEmbedding", "AmplitudeEmbedding", "BasisEmbedding", "IQPEmbedding")


def _lookup(name, choices, kind: str) -> str:
    """Return the canonical spelling of ``name`` (case-insensitive) or raise."""
    if isinstance(name, str):
        for choice in choices:
            if choice.lower() == name.lower():
                return choice
    raise ValueError(f"Unknown {kind} {name!r}. Choose from: {list(choices)}")


def feature_map(name: str, n_features: int, reps: int = 2) -> QuantumCircuit:
    """Build a Qiskit feature map with unbound data parameters.

    Parameters:
        name (str): "PauliFeatureMap", "ZZFeatureMap" or "ZFeatureMap"
        n_features (int): Length of the input vector x; the circuit has one qubit per feature
        reps (int): Number of times the encoding block is repeated (Qiskit's default: 2)

    Returns:
        QuantumCircuit: ``circuit.ordered_parameters`` lists the data parameters
        x[0], ..., x[n_features-1] in order. Bind them to an input vector, for
        example ``circuit.assign_parameters(dict(zip(circuit.ordered_parameters, x)))``.
    """
    from qiskit.circuit.library import PauliFeatureMap, ZFeatureMap, ZZFeatureMap

    name = _lookup(name, QISKIT_FEATURE_MAPS, "feature map")
    if isinstance(n_features, bool) or not isinstance(n_features, int) or n_features < 1:
        raise ValueError(f"n_features must be a positive integer, got {n_features!r}.")
    if isinstance(reps, bool) or not isinstance(reps, int) or reps < 1:
        raise ValueError(f"reps must be a positive integer, got {reps!r}.")
    builder = {"PauliFeatureMap": PauliFeatureMap, "ZZFeatureMap": ZZFeatureMap, "ZFeatureMap": ZFeatureMap}[name]
    return builder(n_features, reps=reps)


def encode(name: str, x: Sequence[float], reps: int = 2) -> QuantumCircuit:
    """Build a Qiskit feature map with the input vector x bound into it.

    The circuit is fully decomposed into basic gates, so it can be passed to
    ``qiskit_to_qlm`` and run on myQLM. (A partial decomposition leaves gates
    that qiskit_to_qlm converts incorrectly.)

    Parameters:
        name (str): "PauliFeatureMap", "ZZFeatureMap" or "ZFeatureMap"
        x (sequence of float): The input vector; one qubit per entry
        reps (int): Number of times the encoding block is repeated (default: 2)
    """
    values = np.asarray(x, dtype=float)
    if values.ndim != 1 or values.size == 0:
        raise ValueError(f"x must be a non-empty 1-D vector, got shape {values.shape}.")
    if not np.all(np.isfinite(values)):
        raise ValueError("x contains NaN or infinite values.")
    circuit = feature_map(name, values.size, reps=reps)
    bound = circuit.assign_parameters(dict(zip(circuit.ordered_parameters, values)))
    return bound.decompose(reps=10)


def embed(name: str, x, wires, **kwargs) -> None:
    """Apply a PennyLane embedding of the input vector x. Call it inside a QNode.

    Parameters:
        name (str): "AngleEmbedding", "AmplitudeEmbedding", "BasisEmbedding" or "IQPEmbedding"
        x: The input vector (not trainable: pass a plain array, or a PennyLane
            array with ``requires_grad=False``)
        wires: The wires to encode onto
        **kwargs: Passed on to the PennyLane template, for example
            ``rotation="Y"`` for AngleEmbedding or ``normalize=True`` for AmplitudeEmbedding

    Example:
        >>> @qml.qnode(qml.device("default.qubit", wires=2))
        ... def circuit(x, weights):
        ...     embed("AngleEmbedding", x, wires=[0, 1])
        ...     qml.BasicEntanglerLayers(weights, wires=[0, 1])
        ...     return qml.expval(qml.PauliZ(0))
    """
    name = _lookup(name, PENNYLANE_EMBEDDINGS, "embedding")
    if len(qml.math.shape(x)) != 1:
        raise ValueError(f"x must be a 1-D vector, got shape {qml.math.shape(x)}.")
    getattr(qml, name)(x, wires=wires, **kwargs)

