"""PennyLane and Qiskit circuits give the same state on myQLM as in their own library."""
import numpy as np
import pennylane as qml
import pytest
from qat.core import Observable, Term
from qat.interop.qiskit import qiskit_to_qlm
from qat.qpus import get_default_qpu
from qiskit.circuit.library import ZZFeatureMap
from qiskit.quantum_info import Statevector

from openvqa.interop.pennylane import pennylane_to_qlm

rng = np.random.default_rng(11)
W2, W3 = [0, 1], [0, 1, 2]
X2, X3 = rng.uniform(0, np.pi, 2), rng.uniform(0, np.pi, 3)


def angles(*shape):
    return rng.uniform(0, 2 * np.pi, shape)


# Each circuit is a PennyLane function and its wires. Random angles are drawn once, as
# default arguments, so PennyLane and myQLM are given exactly the same circuit.
CIRCUITS = {
    "AngleEmbedding": (lambda: qml.AngleEmbedding(X3, wires=W3), W3),
    "AngleEmbedding rotation=Y": (lambda: [qml.Hadamard(w) for w in W2] + [qml.AngleEmbedding(X2, W2, rotation="Y")], W2),
    "AngleEmbedding rotation=Z": (lambda: [qml.Hadamard(w) for w in W2] + [qml.AngleEmbedding(X2, W2, rotation="Z")], W2),
    "BasisEmbedding": (lambda: qml.BasisEmbedding([1, 0, 1], wires=W3), W3),
    "AmplitudeEmbedding": (lambda a=rng.normal(size=8): qml.AmplitudeEmbedding(a, wires=W3, normalize=True), W3),
    "AmplitudeEmbedding pad_with": (lambda: qml.AmplitudeEmbedding([0.6, 0.8, 0.0], wires=W2, pad_with=0.0), W2),
    "IQPEmbedding n_repeats=3": (lambda: qml.IQPEmbedding(X3, wires=W3, n_repeats=3), W3),
    "QAOAEmbedding": (lambda w=angles(2, 6): qml.QAOAEmbedding(X3, w, wires=W3), W3),
    "StronglyEntanglingLayers 3 layers": (lambda w=angles(3, 3, 3): qml.StronglyEntanglingLayers(w, wires=W3), W3),
    "StronglyEntanglingLayers ranges=[2]": (
        lambda w=angles(1, 3, 3): qml.StronglyEntanglingLayers(w, wires=W3, ranges=[2]), W3),
    "BasicEntanglerLayers rotation=RY": (
        lambda w=angles(2, 3): qml.BasicEntanglerLayers(w, wires=W3, rotation=qml.RY), W3),
    "RandomLayers": (lambda w=angles(2, 4): qml.RandomLayers(w, wires=W3, seed=5), W3),
    "SimplifiedTwoDesign": (lambda a=angles(3), w=angles(2, 2, 2): qml.SimplifiedTwoDesign(a, w, wires=W3), W3),
    "embedding + layers": (
        lambda w=angles(2, 3, 3): [qml.AngleEmbedding(X3, W3), qml.StronglyEntanglingLayers(w, wires=W3)], W3),
}


def all_gate_kinds(a=angles(12)):
    for w in W3:
        qml.Hadamard(w)
    qml.PauliX(0), qml.PauliY(1), qml.PauliZ(2), qml.S(0), qml.T(1)
    qml.RX(a[0], 0), qml.RY(a[1], 1), qml.RZ(a[2], 2), qml.PhaseShift(a[3], 0)
    qml.CNOT([0, 1]), qml.CZ([1, 2]), qml.SWAP([0, 2])
    # Gates that PennyLane first breaks down into the ones above
    qml.Rot(a[4], a[5], a[6], 1), qml.CRX(a[7], [2, 0]), qml.Toffoli([0, 1, 2]), qml.MultiRZ(a[8], W3)
    qml.IsingXX(a[9], [0, 1]), qml.U3(a[10], a[11], a[0], 2), qml.SX(0), qml.ControlledPhaseShift(a[1], [1, 0])
    qml.Barrier(W3), qml.Identity(1)


CIRCUITS["every gate kind"] = (all_gate_kinds, W3)


def pennylane_state(qfunc, wires, *args, **kwargs):
    tape = qml.tape.make_qscript(qfunc)(*args, **kwargs)  # the gates only; return values are ignored

    @qml.qnode(qml.device("default.qubit", wires=wires))
    def state():
        for op in tape.operations:
            qml.apply(op)
        return qml.state()

    return np.asarray(state())


def myqlm_state(circuit):
    amplitudes = np.zeros(2 ** circuit.nbqbits, dtype=complex)
    for sample in get_default_qpu().submit(circuit.to_job()):
        amplitudes[sample.state.int] = sample.amplitude
    return amplitudes


def fidelity(a, b):
    return abs(np.vdot(a, b))


@pytest.mark.parametrize("name", CIRCUITS)
def test_same_state_on_myqlm_as_in_pennylane(name):
    qfunc, wires = CIRCUITS[name]
    converted = pennylane_to_qlm(qfunc, wires=wires)
    assert fidelity(pennylane_state(qfunc, wires), myqlm_state(converted)) == pytest.approx(1, abs=1e-9)


def test_arguments_are_passed_on_and_return_values_ignored():
    def model(x, weights, rotation="X"):
        qml.AngleEmbedding(x, wires=W2, rotation=rotation)
        qml.BasicEntanglerLayers(weights, wires=W2)
        return qml.expval(qml.PauliZ(0))

    w = angles(2, 2)
    converted = pennylane_to_qlm(model, X2, w, rotation="Y", wires=W2)
    expected = pennylane_state(model, W2, X2, w, rotation="Y")
    assert fidelity(expected, myqlm_state(converted)) == pytest.approx(1, abs=1e-9)


def test_wires_are_myqlm_qubits_in_the_given_order():
    def labelled():
        qml.RY(0.7, wires="a")
        qml.CNOT(["a", "b"])
    assert fidelity(pennylane_state(labelled, ["a", "b"]),
                    myqlm_state(pennylane_to_qlm(labelled, wires=["a", "b"]))) == pytest.approx(1, abs=1e-9)
    # X on wire 1 of [0, 1] gives |01>; an unused wire stays a qubit
    assert np.allclose(np.abs(myqlm_state(pennylane_to_qlm(lambda: qml.PauliX(1), wires=[0, 1]))), [0, 1, 0, 0])
    assert pennylane_to_qlm(lambda: qml.PauliX(0), wires=W3).nbqbits == 3


@pytest.mark.parametrize("qfunc, wires, message", [
    (lambda: qml.CNOT([0, 2]), [0, 1], "not in wires"),
    (lambda: qml.PauliX(0), [0, 0], "duplicates"),
    (lambda: (qml.Hadamard(0), qml.measure(0)), [0], "cannot be converted"),
], ids=["missing wire", "duplicate wires", "mid-circuit measurement"])
@pytest.mark.filterwarnings("ignore:Operator MidMeasureMP")  # PennyLane's notice before our error
def test_circuits_that_cannot_be_converted_are_refused(qfunc, wires, message):
    with pytest.raises(ValueError, match=message):
        pennylane_to_qlm(qfunc, wires=wires)


def test_expectation_value_on_myqlm_equals_pennylane():
    weights = angles(2, 2, 3)

    def ansatz():
        qml.AngleEmbedding(X2, wires=W2)
        qml.StronglyEntanglingLayers(weights, wires=W2)

    hamiltonian = qml.Hamiltonian([0.5, -0.3, 0.8], [qml.PauliZ(0), qml.PauliX(1), qml.PauliZ(0) @ qml.PauliZ(1)])

    @qml.qnode(qml.device("default.qubit", wires=2))
    def pennylane_value():
        ansatz()
        return qml.expval(hamiltonian)

    observable = Observable(2, pauli_terms=[Term(0.5, "Z", [0]), Term(-0.3, "X", [1]), Term(0.8, "ZZ", [0, 1])])
    job = pennylane_to_qlm(ansatz, wires=W2).to_job("OBS", observable=observable)
    assert get_default_qpu().submit(job).value == pytest.approx(float(pennylane_value()), abs=1e-10)


def test_qiskit_feature_map_runs_on_myqlm_after_full_decomposition():
    feature_map = ZZFeatureMap(2, reps=2).assign_parameters([0.4, 0.9])
    expected = Statevector(feature_map).reverse_qargs().data  # myQLM puts qubit 0 first
    converted = qiskit_to_qlm(feature_map.decompose(reps=10))
    assert fidelity(expected, myqlm_state(converted)) == pytest.approx(1, abs=1e-9)


def test_trainable_angles_give_the_same_circuit_once_bound():
    from openvqa.interop.pennylane import pennylane_ansatz_to_qlm
    weights = angles(2, 3, 3)
    sel = lambda w: qml.StronglyEntanglingLayers(w, wires=W3)
    circuit = pennylane_ansatz_to_qlm(sel, (2, 3, 3), wires=W3)
    bound = circuit.bind_variables({f"θ_{i}": float(v) for i, v in enumerate(weights.ravel())})
    assert fidelity(pennylane_state(sel, W3, weights), myqlm_state(bound)) == pytest.approx(1, abs=1e-9)
