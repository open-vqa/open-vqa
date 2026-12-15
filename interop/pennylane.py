"""Convert PennyLane circuits to myQLM circuits.

This is the PennyLane counterpart of myQLM's own Qiskit converter
(``from qat.interop.qiskit import qiskit_to_qlm``). Write the circuit with
PennyLane's own operations and templates, with any layers, repetitions or
options, then convert it to run on myQLM:

    import pennylane as qml
    from openvqa.interop.pennylane import pennylane_to_qlm

    def circuit(x, weights):
        qml.AngleEmbedding(x, wires=[0, 1])
        qml.StronglyEntanglingLayers(weights, wires=[0, 1])

    qlm_circuit = pennylane_to_qlm(circuit, x, weights, wires=[0, 1])

PennyLane breaks templates down into basic gates, and each gate becomes the
same gate in myQLM. pennylane_to_qlm uses the data and weights exactly as given.
pennylane_ansatz_to_qlm instead keeps the weights as myQLM variables, so that a
myQLM optimizer can tune them (this is how VQE trains a PennyLane circuit):

    circuit = pennylane_ansatz_to_qlm(lambda w: qml.StronglyEntanglingLayers(w, wires=[0, 1]),
                                      weights_shape=(2, 2, 3), wires=[0, 1])
"""
import numbers

import numpy as np
import pennylane as qml
from qat.lang.AQASM import CNOT, CSIGN, PH, RX, RY, RZ, SWAP, H, Program, S, T, X, Y, Z

# PennyLane gate -> the same gate in myQLM (same matrix and angle convention)
_GATES = {
    "Hadamard": H, "PauliX": X, "PauliY": Y, "PauliZ": Z, "S": S, "T": T,
    "RX": RX, "RY": RY, "RZ": RZ, "PhaseShift": PH,
    "CNOT": CNOT, "CZ": CSIGN, "SWAP": SWAP,
}


def _angle(value):
    """A gate angle for myQLM: a float, or a myQLM variable or expression unchanged."""
    if isinstance(value, np.ndarray) and value.ndim == 0:
        value = value.item()  # PennyLane wraps single values in 0-d arrays
    return float(value) if isinstance(value, numbers.Real) else value


def _add_gates(program, qfunc, args, kwargs, wires):
    """Add the gates of a PennyLane function to a myQLM program; return the circuit depth."""
    wires = list(wires)
    if len(set(wires)) != len(wires):
        raise ValueError(f"wires contains duplicates: {wires}")
    tape = qml.tape.make_qscript(qfunc)(*args, **kwargs)
    missing = [w for w in tape.wires if w not in wires]
    if missing:
        raise ValueError(f"The circuit uses wires {missing} that are not in wires={wires}.")

    [tape], _ = qml.transforms.decompose(tape, gate_set=set(_GATES) | {"GlobalPhase"})

    index = {w: i for i, w in enumerate(wires)}
    qubits = program.qalloc(len(wires))
    for op in tape.operations:
        if op.name == "GlobalPhase":
            continue  # a global phase does not change any measurement result
        if op.name not in _GATES:
            raise ValueError(f"PennyLane operation {op.name!r} cannot be converted to a myQLM gate.")
        gate = _GATES[op.name]
        if op.parameters:
            gate = gate(*[_angle(angle) for angle in op.parameters])
        gate(*[qubits[index[w]] for w in op.wires])
    return tape.specs["resources"].depth


def pennylane_to_qlm(qfunc, *args, wires, **kwargs):
    """Convert a PennyLane quantum function to a myQLM circuit.

    Parameters:
        qfunc: A function that applies PennyLane operations (it does not need to
            be a QNode). Anything it returns, such as qml.expval(...), is ignored:
            on myQLM the observable is given with the job.
        *args, **kwargs: Passed on to qfunc.
        wires (list): The circuit's wires in order; wires[i] becomes myQLM qubit i.

    Returns:
        qat.core.Circuit
    """
    program = Program()
    _add_gates(program, qfunc, args, kwargs, wires)
    return program.to_circ()


def weight_names(weights_shape) -> list:
    """Names of the trainable weights, θ_0, θ_1, ..., in the order of the flattened weights."""
    return [f"θ_{i}" for i in range(int(np.prod(weights_shape)))]


def pennylane_ansatz_with_depth(qfunc, weights_shape, wires):
    """pennylane_ansatz_to_qlm, also returning the depth of the circuit."""
    program = Program()
    variables = [program.new_var(float, name) for name in weight_names(weights_shape)]
    weights = np.array(variables, dtype=object).reshape(weights_shape)
    depth = _add_gates(program, qfunc, (weights,), {}, wires)
    return program.to_circ(), depth


def pennylane_ansatz_to_qlm(qfunc, weights_shape, wires):
    """Convert a PennyLane function of trainable weights to a myQLM circuit with variables.

    Parameters:
        qfunc: A function of one argument, the weights, that applies PennyLane operations.
        weights_shape (tuple): Shape of the weights array that qfunc expects.
        wires (list): The circuit's wires in order; wires[i] becomes myQLM qubit i.

    Returns:
        qat.core.Circuit whose variables θ_0, θ_1, ... are the flattened weights. Bind
        them with circuit.bind_variables({...}), or let a myQLM optimizer tune them.
    """
    return pennylane_ansatz_with_depth(qfunc, weights_shape, wires)[0]
