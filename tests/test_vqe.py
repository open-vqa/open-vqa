"""VQE: the tutorial's known answers, settings checks, and the results it reports."""
import warnings

import numpy as np
import pennylane as qml
import pytest
from qat.core import Observable, Term
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector

from openvqa import VQA_myQLM, VQE

# Exact lowest energies of the two toy models, as stated in the README and tutorial
H2_EXACT = -0.5
LIH_EXACT = -1.983153

# The "H2" model in Qiskit's qubit order (rightmost letter = qubit 0)
H2_OPERATOR = SparsePauliOp.from_list([("II", 0.5), ("IZ", 0.5), ("ZI", 0.5), ("XX", 0.25), ("YY", 0.25)])

# Tutorial table: what each ansatz reaches on the H2 model (COBYLA, 2 layers, 300 iterations)
TUTORIAL_TABLE = {
    "ryrz": -0.5, "linear": -0.5, "ry_chain": 0.0,
    "RealAmplitudes": -0.5, "EfficientSU2": -0.5, "TwoLocal": -0.5,
    "StronglyEntanglingLayers": -0.5, "BasicEntanglerLayers": -0.5, "RandomLayers": -0.5,
}


def run(n_qubits=2, engine=None, **settings):
    settings.setdefault("hamiltonian", "H2")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Adam's "runs on PennyLane" warning
        return VQA_myQLM(n_qubits=n_qubits, seed=42, **(engine or {})).run(VQE(**settings))


@pytest.mark.parametrize("hamiltonian, n_qubits, exact", [("H2", 2, H2_EXACT), ("LiH", 4, LIH_EXACT)])
def test_documented_exact_energy_matches_the_operator(hamiltonian, n_qubits, exact):
    matrix = np.asarray(VQE(hamiltonian=hamiltonian).build_hamiltonian(n_qubits).to_matrix(sparse=False))
    assert np.linalg.eigvalsh(matrix).min() == pytest.approx(exact, abs=1e-6)


def test_tutorial_run_reaches_the_exact_energy():
    r = run(ansatz="ryrz", optimizer="cobyla", n_layers=2, max_iterations=300)
    assert r.success and r.convergence is True
    assert r.energy == pytest.approx(H2_EXACT, abs=1e-6)
    assert r.shots == 0 and r.backend.startswith("myQLM")
    assert r.n_evaluations == len(r.intermediate_energies) > 0


def test_tutorial_table_lists_every_ansatz():
    every_ansatz = VQE.SUPPORTED_ANSATZ_INTERNAL + VQE.SUPPORTED_ANSATZ_QISKIT + VQE.SUPPORTED_ANSATZ_TEMPLATES
    assert set(TUTORIAL_TABLE) == set(every_ansatz)


@pytest.mark.parametrize("ansatz, expected", TUTORIAL_TABLE.items())
def test_each_ansatz_gives_the_tutorial_result(ansatz, expected):
    r = run(ansatz=ansatz, n_layers=2, max_iterations=300)
    assert r.energy == pytest.approx(expected, abs=0.02)
    assert r.energy >= H2_EXACT - 1e-9  # with exact energies, never below the true minimum


@pytest.mark.parametrize("ansatz", VQE.SUPPORTED_ANSATZ_PENNYLANE)
def test_pennylane_backend_reaches_the_exact_energy(ansatz):
    r = run(engine={"backend": "pennylane"}, ansatz=ansatz, max_iterations=300)
    assert r.backend == "PennyLane lightning.qubit"
    assert r.energy == pytest.approx(H2_EXACT, abs=0.02)
    assert r.energy >= H2_EXACT - 1e-9


def test_adam_reaches_the_exact_energy_and_counts_its_evaluations():
    r = run(ansatz="ryrz", optimizer="adam", max_iterations=150, optimizer_options={"learning_rate": 0.1})
    assert r.energy == pytest.approx(H2_EXACT, abs=0.01)
    assert r.n_evaluations == len(r.intermediate_energies) == 151  # one per step and the final one
    assert r.energy == r.intermediate_energies[-1]
    assert r.convergence is None  # a fixed number of steps; convergence is not tested


def own_circuit(angle, calls):
    """RY, RY and a CNOT; angle() is applied to every weight, and calls counts the runs."""
    def circuit(w):
        calls.append(1)
        qml.RY(angle(w[0]), wires=0)
        qml.RY(angle(w[1]), wires=1)
        qml.CNOT(wires=[0, 1])
    return circuit


@pytest.mark.parametrize("optimizer", ["adam", "bfgs"])
def test_exact_gradients_and_finite_differences_agree(optimizer):
    # float() hides the angles from PennyLane, so the second run needs finite differences
    results, calls = [], ([], [])
    for angle, count in zip((lambda a: a, float), calls):
        vqe = VQE(ansatz=own_circuit(angle, count), weights_shape=(2,), hamiltonian="ising", optimizer=optimizer,
                  max_iterations=20, optimizer_options={"initial_point": [0.4, 0.9]})
        results.append(VQA_myQLM(n_qubits=2, backend="pennylane").run(vqe))
    exact, finite = results
    assert exact.intermediate_energies == pytest.approx(finite.intermediate_energies, abs=1e-6)
    assert exact.energy < exact.intermediate_energies[0] - 0.01  # both runs did move
    assert len(calls[0]) < len(calls[1])  # the exact gradient needs fewer runs of the circuit


def test_a_circuit_with_a_matrix_of_the_angles_still_runs_with_adam():
    def circuit(w):
        c, s = np.cos(w[0] / 2), np.sin(w[0] / 2)
        qml.QubitUnitary(np.array([[c, -s], [s, c]]), wires=0)  # the same gate as RY(w[0])
        qml.CNOT(wires=[0, 1])
    engine = VQA_myQLM(n_qubits=2, backend="pennylane")
    options = {"weights_shape": (1,), "optimizer": "adam", "max_iterations": 15, "optimizer_options": {"initial_point": [0.4]}}
    energies = [engine.run(VQE(ansatz=ansatz, **options)).energy
                for ansatz in (circuit, lambda w: (qml.RY(w[0], wires=0), qml.CNOT(wires=[0, 1])))]
    assert energies[0] == pytest.approx(energies[1], abs=1e-6)


@pytest.mark.parametrize("optimizer", ["adam", "bfgs", "cobyla"])
def test_a_mistake_in_your_own_circuit_is_reported(optimizer):
    def circuit(w):
        raise RuntimeError("my mistake")
    with pytest.raises(RuntimeError, match="my mistake"):
        VQA_myQLM(n_qubits=2, backend="pennylane").run(VQE(ansatz=circuit, weights_shape=(1,), optimizer=optimizer))


@pytest.mark.parametrize("optimizer", ["cobyla", "nelder-mead", "bfgs", "spsa"])
def test_energy_with_shots_agrees_with_its_angles(optimizer):
    """The lowest noisy energy an optimizer saw is mostly luck; it must not be the reported one."""
    r = run(engine={"shots": 1000}, ansatz="ryrz", optimizer=optimizer, max_iterations=60)
    exact = energy_on_the_myqlm_circuit(r.optimal_parameters)
    assert abs(r.energy - exact) < 8 * r.energy_error  # by chance about once in 50,000 runs


def test_spsa_copes_with_shot_noise():
    r = run(engine={"shots": 1000}, ansatz="ryrz", optimizer="spsa", max_iterations=150)
    assert r.shots == 1000 and r.backend.startswith("myQLM")
    # Judge the angles by their exact energy; the reported one is a noisy estimate of it
    exact = energy_on_the_myqlm_circuit(r.optimal_parameters)
    assert H2_EXACT - 1e-9 <= exact < -0.4
    assert r.energy == pytest.approx(exact, abs=0.15)


def test_spsa_reports_the_energy_of_the_angles_it_returns():
    r = run(ansatz="ryrz", optimizer="spsa", max_iterations=20)
    assert r.energy == pytest.approx(energy_on_the_myqlm_circuit(r.optimal_parameters), abs=1e-6)
    assert r.n_evaluations == len(r.intermediate_energies) == 2 * 20 + 1


def test_spsa_is_refused_on_the_pennylane_backend():
    with pytest.raises(ValueError, match="myQLM backend only"):
        run(engine={"backend": "pennylane"}, optimizer="spsa")


class TwoValleys(VQE):
    """One angle w with energy 0.3 sin(w) + cos(2w): a valley at -0.7 and a deeper one at -1.3."""

    def build_hamiltonian(self, n_qubits):
        return Observable(2, pauli_terms=[Term(0.3, "X", [0]), Term(1.0, "Z", [1])])


def two_valleys_circuit(w):
    qml.RY(w[0], wires=0)
    qml.RY(2 * w[0], wires=1)


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_random_starts_find_the_deeper_valley(backend):
    vqe = TwoValleys(ansatz=two_valleys_circuit, weights_shape=(1,), n_starts=6)
    result = VQA_myQLM(n_qubits=2, backend=backend, seed=42).run(vqe)
    assert max(result.start_energies) == pytest.approx(-0.7, abs=1e-4)  # some starts get stuck
    assert result.energy == pytest.approx(-1.3, abs=1e-4)
    assert np.sin(result.optimal_parameters["θ_0"]) == pytest.approx(-1.0, abs=1e-3)  # the kept run's own angle


def test_lih_runs_and_stays_above_the_exact_energy():
    r = run(n_qubits=4, hamiltonian="LiH", ansatz="ryrz", max_iterations=300)
    assert r.success
    assert LIH_EXACT - 1e-9 <= r.energy < 0


def energy_on_the_myqlm_circuit(parameters):
    """Put angles by name into the ryrz circuit that the myQLM path runs, and compute the H2 energy."""
    circuit, params = VQE(ansatz="ryrz").build_ansatz(2)
    bound = circuit.assign_parameters({p: parameters[p.name] for p in params})
    return float(np.real(Statevector(bound).expectation_value(H2_OPERATOR)))


@pytest.mark.parametrize("engine, optimizer", [({}, "cobyla"), ({"backend": "pennylane"}, "cobyla"), ({}, "adam")],
                         ids=["myQLM", "PennyLane", "Adam"])
def test_optimal_parameters_are_named_angles_on_every_path(engine, optimizer):
    r = run(engine=engine, ansatz="ryrz", optimizer=optimizer, max_iterations=150,
            optimizer_options={"learning_rate": 0.1})
    names = {f"θ_q{q}_L{layer}_{gate}" for q in range(2) for layer in range(2) for gate in ("RY", "RZ")}
    assert set(r.optimal_parameters) == names
    assert all(type(angle) is float for angle in r.optimal_parameters.values())
    assert type(r.energy) is float
    assert energy_on_the_myqlm_circuit(r.optimal_parameters) == pytest.approx(r.energy, abs=1e-6)


def test_ryrz_parameter_names_match_their_gates():
    circuit, _ = VQE(ansatz="ryrz", n_layers=3).build_ansatz(3)
    for instruction in circuit.data:
        gate = instruction.operation.name
        if gate in ("ry", "rz"):
            (param,) = instruction.operation.params[0].parameters
            qubit = circuit.find_bit(instruction.qubits[0]).index
            assert param.name.startswith(f"θ_q{qubit}_") and param.name.endswith(gate.upper())


@pytest.mark.parametrize("settings, message", [
    (dict(optimizer="newton"), "not supported"),
    (dict(ansatz="nope"), "not supported"),
    (dict(ansatz="uccsd"), "ry_chain"),
    (dict(ansatz="RealAmplitudes", optimizer="adam"), "optimizer='adam'"),
])
def test_invalid_settings_are_refused_when_created(settings, message):
    with pytest.raises(ValueError, match=message):
        VQE(**settings)


@pytest.mark.parametrize("hamiltonian, n_qubits", [("H2", 4), ("LiH", 2)])
def test_wrong_number_of_qubits_is_refused(hamiltonian, n_qubits):
    with pytest.raises(ValueError, match="uses exactly"):
        VQA_myQLM(n_qubits=n_qubits).run(VQE(hamiltonian=hamiltonian))


@pytest.mark.parametrize("field", [0, 0.37, 1.0, -1.25, 2.718])
def test_ising_exact_energy_for_any_field(field):
    # Two spins can be solved by hand: the lowest energy is -sqrt(1 + 4 field^2)
    assert VQE(hamiltonian="ising", field=field).exact_energy(2) == pytest.approx(-np.sqrt(1 + 4 * field ** 2))


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_vqe_solves_the_two_spin_ising_chain(backend):
    vqe = VQE(hamiltonian="ising", field=0.37, max_iterations=500)
    r = VQA_myQLM(n_qubits=2, seed=42, backend=backend).run(vqe)
    assert r.energy == pytest.approx(vqe.exact_energy(2), abs=0.01)


def test_exact_energy_is_the_same_by_both_methods():
    vqe = VQE(hamiltonian="ising")  # field defaults to 1; 7 qubits use the sparse solver
    matrix = np.asarray(vqe.build_hamiltonian(7).to_matrix(sparse=False))
    assert vqe.exact_energy(7) == pytest.approx(np.linalg.eigvalsh(matrix)[0])
    with pytest.raises(ValueError, match="limited to 14 qubits"):
        vqe.exact_energy(15)


@pytest.mark.parametrize("settings, message", [
    (dict(hamiltonian="H2", field=0.5), "'ising' only"),
    (dict(hamiltonian="ising", field="strong"), "real number"),
    (dict(hamiltonian="ising", field=float("nan")), "real number"),
])
def test_wrong_field_is_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        VQE(**settings)


# 0.5 + 0.7 Z0 X2 - 0.4 Y1 + 0.3 X0, written in each library; it changes if qubits are swapped
SAME_HAMILTONIAN = {
    "myQLM": Observable(3, pauli_terms=[Term(0.7, "ZX", [0, 2]), Term(-0.4, "Y", [1]), Term(0.3, "X", [0])],
                        constant_coeff=0.5),
    "PennyLane": 0.5 * qml.Identity(0) + 0.7 * qml.Z(0) @ qml.X(2) - 0.4 * qml.Y(1) + 0.3 * qml.X(0),
    "Qiskit": SparsePauliOp.from_list([("III", 0.5), ("XIZ", 0.7), ("IYI", -0.4), ("IIX", 0.3)]),
}


@pytest.mark.parametrize("library", SAME_HAMILTONIAN)
def test_own_hamiltonian_is_the_same_from_every_library(library):
    expected = qml.matrix(SAME_HAMILTONIAN["PennyLane"], wire_order=[0, 1, 2])
    observable = VQE(hamiltonian=SAME_HAMILTONIAN[library]).build_hamiltonian(3)
    assert np.allclose(observable.to_matrix(sparse=False), expected)


@pytest.mark.parametrize("library, backend", [("myQLM", "pennylane"), ("PennyLane", "qat.simulators.qubit"),
                                              ("Qiskit", "pennylane")])
def test_vqe_solves_your_own_hamiltonian(library, backend):
    vqe = VQE(hamiltonian=SAME_HAMILTONIAN[library], ansatz="StronglyEntanglingLayers", optimizer="bfgs")
    result = VQA_myQLM(n_qubits=3, backend=backend, seed=1).run(vqe)
    assert result.energy == pytest.approx(vqe.exact_energy(3), abs=1e-4)
    assert vqe.exact_energy(3) == pytest.approx(0.5 - 0.4 - np.hypot(0.7, 0.3))


@pytest.mark.parametrize("hamiltonian, n_qubits, message", [
    (SAME_HAMILTONIAN["myQLM"], 2, "Set n_qubits"),
    (SAME_HAMILTONIAN["PennyLane"], 2, "Set n_qubits"),
    (SAME_HAMILTONIAN["Qiskit"], 2, "Set n_qubits"),
    (qml.Z("a"), 1, "Set n_qubits"),
    (SparsePauliOp(["XY"], [1j]), 2, "real coefficients"),
    (qml.Hermitian(np.eye(2), 0), 1, "Pauli"),
])
def test_own_hamiltonian_that_does_not_fit_is_refused(hamiltonian, n_qubits, message):
    with pytest.raises(ValueError, match=message):
        VQA_myQLM(n_qubits=n_qubits).run(VQE(hamiltonian=hamiltonian))


@pytest.mark.parametrize("wrong", [None, 3.0, [("ZZ", 1.0)], np.eye(4)])
def test_wrong_type_of_hamiltonian_is_refused_when_created(wrong):
    with pytest.raises(ValueError, match="hamiltonian must be"):
        VQE(hamiltonian=wrong)


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_h2_molecule_as_in_the_readme(backend):
    molecule = qml.qchem.Molecule(["H", "H"], np.array([[0, 0, 0], [0, 0, 0.74]]), unit="angstrom")
    hamiltonian, n_qubits = qml.qchem.molecular_hamiltonian(molecule)
    start = qml.qchem.hf_state(2, n_qubits)
    singles, doubles = qml.qchem.excitations(2, n_qubits)

    def circuit(w):
        qml.AllSinglesDoubles(w, wires=range(n_qubits), hf_state=start, singles=singles, doubles=doubles)

    vqe = VQE(hamiltonian=hamiltonian, ansatz=circuit, weights_shape=(len(singles) + len(doubles),), optimizer="bfgs")
    result = VQA_myQLM(n_qubits=n_qubits, backend=backend, seed=1).run(vqe)
    assert result.energy == pytest.approx(-1.137284, abs=2e-6)  # Hartree, in the STO-3G basis
    assert result.energy == pytest.approx(vqe.exact_energy(n_qubits), abs=1e-6)


@pytest.mark.parametrize("ansatz, backend", [(ansatz, "qat.simulators.qubit") for ansatz in TUTORIAL_TABLE]
                         + [(ansatz, "pennylane") for ansatz in VQE.SUPPORTED_ANSATZ_PENNYLANE])
def test_every_ansatz_runs_with_one_qubit(ansatz, backend):
    vqe = VQE(hamiltonian=Observable(1, pauli_terms=[Term(1.0, "Z", [0])]), ansatz=ansatz, max_iterations=200)
    result = VQA_myQLM(n_qubits=1, backend=backend, seed=1).run(vqe)
    assert result.energy == pytest.approx(-1.0, abs=1e-3)


def test_unknown_hamiltonian_is_refused():
    with pytest.raises(ValueError, match="Unknown Hamiltonian"):
        VQA_myQLM(n_qubits=2).run(VQE(hamiltonian="He"))


class CustomHamiltonianVQE(VQE):  # the README's "Custom Hamiltonian" example
    def build_hamiltonian(self, n_qubits):
        terms = [Term(0.5, [], []), Term(0.25, ["Z"], [0]), Term(0.25, ["X", "X"], [0, 1])]
        return Observable(n_qubits, pauli_terms=terms)


class CustomAnsatzVQE(VQE):  # the README's "Custom Ansatz" example
    def build_ansatz(self, n_qubits):
        circuit = QuantumCircuit(n_qubits)
        params = [Parameter(f"θ_{q}") for q in range(n_qubits)]
        for q in range(n_qubits):
            circuit.ry(params[q], q)
        for q in range(n_qubits - 1):
            circuit.cx(q, q + 1)
        return circuit, params


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_readme_custom_hamiltonian_example(backend):
    algorithm = CustomHamiltonianVQE(ansatz="ryrz", max_iterations=300)
    exact = np.linalg.eigvalsh(np.asarray(algorithm.build_hamiltonian(2).to_matrix(sparse=False))).min()
    result = VQA_myQLM(n_qubits=2, seed=42, backend=backend).run(algorithm)
    assert result.energy == pytest.approx(exact, abs=1e-3)


def test_readme_custom_ansatz_example_runs_on_myqlm():
    result = VQA_myQLM(n_qubits=2, seed=42).run(CustomAnsatzVQE(hamiltonian="H2", max_iterations=200))
    assert result.energy == pytest.approx(H2_EXACT, abs=1e-6)
    assert set(result.optimal_parameters) == {"θ_0", "θ_1"}


@pytest.mark.parametrize("engine, optimizer", [({"backend": "pennylane"}, "cobyla"), ({}, "adam")],
                         ids=["PennyLane", "Adam"])
def test_custom_ansatz_is_refused_on_the_pennylane_path(engine, optimizer):
    with pytest.raises(ValueError, match="custom build_ansatz"):
        VQA_myQLM(n_qubits=2, **engine).run(CustomAnsatzVQE(hamiltonian="H2", optimizer=optimizer))


@pytest.mark.parametrize("removed", ["feature_map", "embedding"])
def test_data_encodings_are_not_vqe_options(removed):
    with pytest.raises(TypeError, match=removed):
        VQE(**{removed: "AngleEmbedding"})


# --- Your own PennyLane circuit as the ansatz -------------------------------------------
def two_design(weights):  # the user's own PennyLane function: initial layer, then 2 layers
    qml.SimplifiedTwoDesign(weights[0, :2], weights[1:].reshape(2, 1, 2), wires=[0, 1])


def energy_of_pennylane_angles(qfunc, shape, angles, hamiltonian="H2", n_qubits=2):
    """Energy of the given angles in the circuit the myQLM path builds from a PennyLane function."""
    from qat.qpus import get_default_qpu
    from openvqa.interop.pennylane import pennylane_ansatz_to_qlm
    circuit = pennylane_ansatz_to_qlm(qfunc, shape, range(n_qubits)).bind_variables(angles)
    observable = VQE(hamiltonian=hamiltonian).build_hamiltonian(n_qubits)
    return get_default_qpu().submit(circuit.to_job("OBS", observable=observable)).value


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_own_pennylane_ansatz_runs_on_both_backends(backend):
    r = VQA_myQLM(n_qubits=2, seed=42, backend=backend).run(
        VQE(hamiltonian="H2", ansatz=two_design, weights_shape=(3, 2), max_iterations=300))
    assert r.energy == pytest.approx(H2_EXACT, abs=0.01)
    assert set(r.optimal_parameters) == {f"θ_{i}" for i in range(6)}
    # Both backends run the same circuit: these angles give the same energy on myQLM
    assert energy_of_pennylane_angles(two_design, (3, 2), r.optimal_parameters) == pytest.approx(r.energy, abs=1e-6)


def test_named_template_is_the_real_pennylane_circuit_on_myqlm():
    r = VQA_myQLM(n_qubits=2, seed=42, backend="pennylane").run(
        VQE(hamiltonian="H2", ansatz="StronglyEntanglingLayers", max_iterations=300))
    sel = lambda w: qml.StronglyEntanglingLayers(w, wires=[0, 1])
    assert energy_of_pennylane_angles(sel, (2, 2, 3), r.optimal_parameters) == pytest.approx(r.energy, abs=1e-6)


@pytest.mark.parametrize("settings, message", [
    (dict(ansatz=two_design), "needs weights_shape"),
    (dict(ansatz=two_design, weights_shape=(3, 0)), "needs weights_shape"),
    (dict(ansatz="ryrz", weights_shape=(2, 2)), "own PennyLane ansatz only"),
])
def test_weights_shape_is_checked(settings, message):
    with pytest.raises(ValueError, match=message):
        VQE(**settings)
