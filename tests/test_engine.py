"""The engine: input checks, error handling, warnings and the results table."""
import pathlib
import warnings

import numpy as np
import pytest

import openvqa
from openvqa import VQA_myQLM, VQE, QAOA
from openvqa.engine import VQAResults

PACKAGE_DIR = pathlib.Path(openvqa.__file__).resolve().parent


@pytest.mark.parametrize("settings, message", [
    (dict(backend="aer"), "Unsupported backend"),
    (dict(n_qubits=0), "n_qubits"),
    (dict(n_qubits=2.5), "n_qubits"),
    (dict(n_qubits=True), "n_qubits"),
    (dict(shots=-1), "shots"),
    (dict(shots=1.5), "shots"),
])
def test_invalid_engine_settings_are_refused(settings, message):
    with pytest.raises(ValueError, match=message):
        VQA_myQLM(**settings)


def test_errors_are_raised_by_default():
    with pytest.raises(ValueError, match="uses exactly 2 qubits"):
        VQA_myQLM(n_qubits=4).run(VQE(hamiltonian="H2"))


def test_raise_on_error_false_returns_a_failed_result():
    result = VQA_myQLM(n_qubits=4, raise_on_error=False).run(VQE(hamiltonian="H2"))
    assert result.success is False
    assert "uses exactly 2 qubits" in result.error
    assert "Failed" in repr(result)


def test_results_table_shows_only_what_was_measured():
    table = repr(VQA_myQLM(n_qubits=2, seed=42).run(VQE(hamiltonian="H2", max_iterations=50)))
    assert "0 (exact expectation)" in table and "Completed" in table
    assert "Barren" not in table
    empty = repr(VQAResults())
    assert "Not reported" in empty and "Failed" in empty


def test_shots_are_used_on_myqlm():
    result = VQA_myQLM(n_qubits=2, shots=1000, seed=42).run(VQE(hamiltonian="H2", max_iterations=50))
    assert result.shots == 1000 and "1000 (sampled)" in repr(result)
    assert np.isfinite(result.energy)


def test_unknown_optimizer_name_is_refused():
    with pytest.raises(ValueError, match="Unknown optimizer"):
        VQA_myQLM(n_qubits=2).create_optimizer("slsqp")


# engine settings, optimizer, the parts the warning must contain ([] = no warning)
SWITCH_CASES = [
    (dict(), "cobyla", []),
    (dict(shots=1000), "cobyla", []),  # myQLM uses the shots
    (dict(backend="pennylane"), "cobyla", []),
    (dict(backend="pennylane", shots=1000), "cobyla", ["shots=1000 is ignored"]),
    (dict(), "adam", ["not on the requested myQLM backend"]),
    (dict(shots=1000), "adam", ["not on the requested myQLM backend", "shots=1000 is ignored"]),
    (dict(backend="pennylane"), "adam", []),
]


@pytest.mark.parametrize("algorithm", ["VQE", "QAOA"])
@pytest.mark.parametrize("engine, optimizer, expected", SWITCH_CASES)
def test_warning_names_exactly_what_was_switched(algorithm, engine, optimizer, expected):
    if algorithm == "VQE":
        alg, n_qubits = VQE(hamiltonian="H2", optimizer=optimizer, max_iterations=20), 2
    else:
        alg, n_qubits = QAOA(graph_size=3, optimizer=optimizer, max_iterations=20), 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = VQA_myQLM(n_qubits=n_qubits, seed=1, **engine).run(alg)
    ours = [str(w.message) for w in caught if pathlib.Path(w.filename).resolve().is_relative_to(PACKAGE_DIR)]
    if expected:
        assert len(ours) == 1 and all(part in ours[0] for part in expected), ours
    else:
        assert ours == []
    assert result.success
