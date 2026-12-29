"""QAOA on MaxCut: the tutorial's known answers, settings checks, and the results it reports."""
import itertools
import warnings

import networkx as nx
import numpy as np
import pytest
from qat.core import Observable, Term
from qat.lang.AQASM import Program, X
from qat.qpus import get_default_qpu
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
from qiskit.quantum_info import SparsePauliOp, Statevector

from openvqa import VQA_myQLM, QAOA, VQE

TRIANGLE = [(0, 1), (1, 2), (0, 2)]
SQUARE = [(0, 1), (1, 2), (2, 3), (3, 0)]
WEIGHTED_TRIANGLE = [(0, 1, 1.0), (1, 2, 1.7), (0, 2, 0.6)]


def graph(edges):
    """A graph from (u, v) or (u, v, weight) edges; weight 1 when not given."""
    g = nx.Graph()
    for u, v, *weight in edges:
        g.add_edge(u, v, weight=weight[0] if weight else 1.0)
    return g


def cut_value(g, groups):
    return sum(data["weight"] for u, v, data in g.edges(data=True) if groups[u] != groups[v])


def max_cut(g):
    return max(cut_value(g, groups) for groups in itertools.product([0, 1], repeat=g.number_of_nodes()))


def run(g, engine=None, **settings):
    algorithm = QAOA(graph_size=g.number_of_nodes(), **settings)
    algorithm.graph = g
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # Adam's "runs on PennyLane" warning
        result = VQA_myQLM(n_qubits=g.number_of_nodes(), seed=0, **(engine or {})).run(algorithm)
    return result, algorithm


def test_energy_of_every_split_is_minus_its_cut():
    g = graph(WEIGHTED_TRIANGLE)
    algorithm = QAOA(graph_size=3)
    algorithm.graph = g
    observable = algorithm.build_observable()
    for groups in itertools.product([0, 1], repeat=3):
        program = Program()
        qubits = program.qalloc(3)
        for qubit, group in zip(qubits, groups):
            if group:
                X(qubit)
        job = program.to_circ().to_job("OBS", observable=observable)
        assert get_default_qpu().submit(job).value == pytest.approx(-cut_value(g, groups), abs=1e-9)


@pytest.mark.parametrize("edges, p, expected", [(TRIANGLE, 1, 2.0), (SQUARE, 1, 3.0), (SQUARE, 2, 4.0)],
                         ids=["triangle p=1", "square p=1", "square p=2"])
def test_tutorial_expected_cuts(edges, p, expected):
    result, _ = run(graph(edges), p=p, max_iterations=300)
    assert -result.energy == pytest.approx(expected, abs=1e-3)


def test_assigned_graph_is_used():
    g = graph(WEIGHTED_TRIANGLE)
    result, algorithm = run(g, p=2, max_iterations=200)
    assert algorithm.graph is g
    assert 0 < -result.energy <= max_cut(g) + 1e-9


def test_random_graph_when_none_is_assigned():
    result = VQA_myQLM(n_qubits=4, seed=3).run(QAOA(graph_size=4, max_iterations=50))
    assert result.success and result.energy < 0


@pytest.mark.parametrize("engine, optimizer", [({"backend": "pennylane"}, "cobyla"), ({}, "adam")],
                         ids=["PennyLane", "Adam"])
def test_pennylane_path_finds_the_triangle_cut(engine, optimizer):
    result, _ = run(graph(TRIANGLE), engine=engine, optimizer=optimizer, max_iterations=100,
                    optimizer_options={"learning_rate": 0.05})
    assert result.backend == "PennyLane lightning.qubit"
    assert -result.energy == pytest.approx(2.0, abs=1e-2)


@pytest.mark.parametrize("engine, optimizer", [({}, "cobyla"), ({"backend": "pennylane"}, "cobyla"), ({}, "adam"),
                                               ({}, "spsa")], ids=["myQLM", "PennyLane", "Adam", "SPSA"])
def test_optimal_parameters_are_named_angles_on_every_path(engine, optimizer):
    g = graph(WEIGHTED_TRIANGLE)
    result, algorithm = run(g, engine=engine, optimizer=optimizer, p=2, max_iterations=150,
                            optimizer_options={"learning_rate": 0.05})
    assert set(result.optimal_parameters) == {"γ_0", "β_0", "γ_1", "β_1"}
    assert all(type(angle) is float for angle in result.optimal_parameters.values())
    # The same angles, put by name into the circuit the myQLM path runs, give the reported energy
    circuit, params = algorithm.build_circuit()
    state = Statevector(circuit.assign_parameters({p: result.optimal_parameters[p.name] for p in params}))
    total_weight = sum(data["weight"] for _, _, data in g.edges(data=True))
    minus_cut = SparsePauliOp.from_sparse_list(
        [("ZZ", [u, v], data["weight"] / 2) for u, v, data in g.edges(data=True)] + [("", [], -total_weight / 2)], 3)
    assert float(np.real(state.expectation_value(minus_cut))) == pytest.approx(result.energy, abs=1e-6)


@pytest.mark.parametrize("settings, message", [
    (dict(problem="maxsat"), "not supported"),
    (dict(graph_size=1), "graph_size"),
    (dict(graph_size=3.0), "graph_size"),
    (dict(p=0), "number of QAOA layers"),
])
def test_invalid_settings_are_refused_when_created(settings, message):
    with pytest.raises(ValueError, match=message):
        QAOA(**settings)


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_engine_qubits_must_match_graph_size(backend):
    with pytest.raises(ValueError, match=r"Use VQA_myQLM\(n_qubits=4\)"):
        VQA_myQLM(n_qubits=2, backend=backend).run(QAOA(graph_size=4))


def test_graph_nodes_must_be_numbered_from_zero():
    algorithm = QAOA(graph_size=3)
    algorithm.graph = nx.relabel_nodes(graph(TRIANGLE), {0: "a", 1: "b", 2: "c"})
    with pytest.raises(ValueError, match="labelled 0"):
        VQA_myQLM(n_qubits=3).run(algorithm)


def test_graph_must_have_graph_size_nodes():
    algorithm = QAOA(graph_size=4)
    algorithm.graph = graph(TRIANGLE)
    with pytest.raises(ValueError, match="graph_size=4"):
        VQA_myQLM(n_qubits=4).run(algorithm)


def test_graph_option_sets_the_graph_and_its_size():
    g = graph(WEIGHTED_TRIANGLE)
    algorithm = QAOA(graph=g)
    assert algorithm.graph is g and algorithm.graph_size == 3
    by_option = VQA_myQLM(n_qubits=3, backend="pennylane", seed=0).run(QAOA(graph=g, max_iterations=50))
    by_attribute, _ = run(g, engine={"backend": "pennylane"}, max_iterations=50)
    assert by_option.energy == by_attribute.energy
    assert QAOA().graph_size == 4  # as before, without a graph


@pytest.mark.parametrize("settings, message", [
    ({"graph": graph(TRIANGLE), "graph_size": 4}, "graph_size=4"),
    ({"graph": nx.path_graph(["a", "b"])}, "labelled"),
    ({"graph": nx.MultiGraph([(0, 1), (0, 1)])}, "simple graph"),
    ({"graph": TRIANGLE}, "networkx"),
])
def test_wrong_graph_is_refused_when_created(settings, message):
    with pytest.raises(ValueError, match=message):
        QAOA(**settings)


@pytest.mark.parametrize("engine, optimizer", [({}, "cobyla"), ({"backend": "pennylane"}, "bfgs"), ({}, "adam")],
                         ids=["myQLM", "PennyLane", "Adam"])
def test_best_split_reaches_the_maximum_cut(engine, optimizer):
    g = graph([(0, 1, 1.0), (1, 2, 2.0), (2, 3, 1.5), (0, 2, 0.5)])
    result, _ = run(g, engine=engine, optimizer=optimizer, max_iterations=60)
    assert result.best_cut == pytest.approx(cut_value(g, result.best_split)) == pytest.approx(max_cut(g))
    assert f"Best Split Found             : {result.best_split}" in repr(result)


def test_best_split_lists_node_0_first(monkeypatch):
    monkeypatch.setattr(Statevector, "sample_counts", lambda self, shots: {"001": shots})  # Qiskit writes qubit 0 last
    result, _ = run(graph([(0, 1, 1.0), (1, 2, 5.0)]), engine={"backend": "pennylane"}, max_iterations=20)
    assert result.best_split == [1, 0, 0] and result.best_cut == 1.0


def test_graph_with_repeated_edges_is_refused():
    algorithm = QAOA(graph_size=2)
    algorithm.graph = nx.MultiGraph([(0, 1, {"weight": 2.0}), (0, 1, {"weight": 3.0})])
    with pytest.raises(ValueError, match="sum of their weights"):
        VQA_myQLM(n_qubits=2).run(algorithm)


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_graph_with_an_edge_from_a_node_to_itself_is_refused(backend):
    algorithm = QAOA(graph_size=3)
    algorithm.graph = graph(TRIANGLE + [(1, 1)])
    with pytest.raises(ValueError, match="connect a node to itself"):
        VQA_myQLM(n_qubits=3, backend=backend).run(algorithm)


class OnesProblem(QAOA):
    """A problem other than MaxCut: the lowest energy, -3, has all three qubits in state 1."""

    def build_observable(self):
        return Observable(3, pauli_terms=[Term(1.0, "Z", [q]) for q in range(3)])

    def build_circuit(self):
        gamma, beta = Parameter("γ_0"), Parameter("β_0")
        circuit = QuantumCircuit(3)
        for q in range(3):
            circuit.h(q)
            circuit.rz(2 * gamma, q)
            circuit.rx(2 * beta, q)
        return circuit, [gamma, beta]


def test_own_problem_runs_on_myqlm():
    result = VQA_myQLM(n_qubits=3, seed=1).run(OnesProblem(graph_size=3, max_iterations=300))
    assert result.energy == pytest.approx(-3.0, abs=1e-3)


@pytest.mark.parametrize("engine, optimizer", [({"backend": "pennylane"}, "cobyla"), ({}, "adam")],
                         ids=["PennyLane", "Adam"])
def test_own_problem_is_refused_on_the_pennylane_path(engine, optimizer):
    """It used to solve MaxCut instead, without a word."""
    with pytest.raises(ValueError, match="myQLM backend only"):
        VQA_myQLM(n_qubits=3, **engine).run(OnesProblem(graph_size=3, optimizer=optimizer))


@pytest.mark.parametrize("removed", ["ansatz", "feature_map", "embedding"])
def test_removed_options_are_refused(removed):
    with pytest.raises(TypeError, match=removed):
        QAOA(**{removed: "RealAmplitudes"})


def test_maxcut_with_a_general_circuit_via_vqe():
    """The README's route for a general-purpose circuit on MaxCut: VQE with QAOA's observable."""
    algorithm = QAOA(graph_size=3)
    algorithm.graph = graph(TRIANGLE)

    class MaxCutVQE(VQE):
        def build_hamiltonian(self, n_qubits):
            return algorithm.build_observable()

    result = VQA_myQLM(n_qubits=3, seed=0).run(MaxCutVQE(ansatz="RealAmplitudes", max_iterations=200))
    assert -result.energy == pytest.approx(2.0, abs=1e-2)
