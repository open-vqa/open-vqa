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
same gate in myQLM. Angles must be numbers: the myQLM circuit uses the data
and weights exactly as given.
"""
import pennylane as qml
from qat.lang.AQASM import CNOT, CSIGN, PH, RX, RY, RZ, SWAP, H, Program, S, T, X, Y, Z

# PennyLane gate -> the same gate in myQLM (same matrix and angle convention)
_GATES = {
    "Hadamard": H, "PauliX": X, "PauliY": Y, "PauliZ": Z, "S": S, "T": T,
    "RX": RX, "RY": RY, "RZ": RZ, "PhaseShift": PH,
    "CNOT": CNOT, "CZ": CSIGN, "SWAP": SWAP,
}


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
    wires = list(wires)
    if len(set(wires)) != len(wires):
        raise ValueError(f"wires contains duplicates: {wires}")
    tape = qml.tape.make_qscript(qfunc)(*args, **kwargs)
    missing = [w for w in tape.wires if w not in wires]
    if missing:
        raise ValueError(f"The circuit uses wires {missing} that are not in wires={wires}.")

    [tape], _ = qml.transforms.decompose(tape, gate_set=set(_GATES) | {"GlobalPhase"})

    index = {w: i for i, w in enumerate(wires)}
    program = Program()
    qubits = program.qalloc(len(wires))
    for op in tape.operations:
        if op.name == "GlobalPhase":
            continue  # a global phase does not change any measurement result
        if op.name not in _GATES:
            raise ValueError(f"PennyLane operation {op.name!r} cannot be converted to a myQLM gate.")
        gate = _GATES[op.name]
        if op.parameters:
            gate = gate(*[float(angle) for angle in op.parameters])
        gate(*[qubits[index[w]] for w in op.wires])
    return program.to_circ()
