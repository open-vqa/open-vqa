"""The engine: input checks, error handling, warnings and the results table."""
import contextlib
import io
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


@pytest.mark.parametrize("algorithm, n_qubits", [
    (VQE(hamiltonian="H2", max_iterations=30), 2), (QAOA(graph_size=3, max_iterations=30), 3),
], ids=["VQE", "QAOA"])
def test_energy_with_shots_is_measured_again_and_has_an_error_bar(algorithm, n_qubits):
    result = VQA_myQLM(n_qubits=n_qubits, shots=1000, seed=42).run(algorithm)
    final = result.intermediate_energies[-10:]  # ten new measurements at the final angles
    assert result.energy == pytest.approx(np.mean(final))
    assert result.energy_error == pytest.approx(np.std(final, ddof=1) / np.sqrt(10))
    assert 0 < result.energy_error < 0.05
    assert result.n_evaluations == len(result.intermediate_energies)
    assert f"+/- {result.energy_error:.4f}" in repr(result)


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
def test_exact_energy_has_no_error(backend):
    result = VQA_myQLM(n_qubits=2, backend=backend, seed=42).run(VQE(hamiltonian="H2", max_iterations=30))
    assert result.energy_error == 0.0
    assert "+/-" not in repr(result)


def print_in_the_old_windows_encoding(run):
    """Call run() with cp1252 output, as for a pipe or log file on Windows: it has no θ and no check mark."""
    output = io.TextIOWrapper(io.BytesIO(), encoding="cp1252")
    with contextlib.redirect_stdout(output):
        print(run())
    output.flush()
    return output.buffer.getvalue().decode("cp1252")


@pytest.mark.parametrize("algorithm, n_qubits, angle", [
    (VQE(ansatz="ryrz", max_iterations=5), 2, "theta_q0_L0_RY"),
    (VQE(ansatz="RealAmplitudes", max_iterations=5), 2, "theta[0]"),
    (QAOA(graph_size=3, max_iterations=5), 3, "gamma_0"),
], ids=["ryrz", "RealAmplitudes", "QAOA"])
def test_results_print_in_the_old_windows_encoding(algorithm, n_qubits, angle):
    text = print_in_the_old_windows_encoding(
        lambda: VQA_myQLM(n_qubits=n_qubits, seed=1, verbose=True).run(algorithm))
    assert "Completed" in text and angle in text


def test_errors_print_in_the_old_windows_encoding():
    text = print_in_the_old_windows_encoding(
        lambda: VQA_myQLM(n_qubits=2, raise_on_error=False).run(VQE(hamiltonian="Δ")))
    assert "Error during execution" in text and "Failed" in text


@pytest.mark.parametrize("algorithm", [VQE, QAOA])
@pytest.mark.parametrize("max_iterations", [-5, 0, 1.5, "50", True])
def test_wrong_max_iterations_is_refused(algorithm, max_iterations):
    with pytest.raises(ValueError, match="max_iterations must be a positive integer"):
        algorithm(max_iterations=max_iterations)


@pytest.mark.parametrize("algorithm", [VQE, QAOA])
def test_default_max_iterations_suits_the_optimizer(algorithm):
    for optimizer in ("cobyla", "nelder-mead", "bfgs"):  # these stop by themselves
        assert algorithm(optimizer=optimizer).max_iterations == 1000
    for optimizer in ("adam", "spsa"):  # these always run every iteration
        assert algorithm(optimizer=optimizer).max_iterations == 100
    assert algorithm(max_iterations=20).max_iterations == 20


@pytest.mark.parametrize("backend", ["qat.simulators.qubit", "pennylane"])
@pytest.mark.parametrize("algorithm, n_qubits", [
    (VQE(hamiltonian="H2", max_iterations=15, n_starts=3), 2), (QAOA(graph_size=3, max_iterations=5, n_starts=3), 3),
], ids=["VQE", "QAOA"])
def test_the_best_of_several_random_starts_is_kept(backend, algorithm, n_qubits):
    result = VQA_myQLM(n_qubits=n_qubits, backend=backend, seed=1).run(algorithm)
    assert len(set(result.start_energies)) == 3  # new random angles each time
    assert result.energy == min(result.start_energies)
    assert result.energy == pytest.approx(min(result.intermediate_energies))  # the kept run's own history
    assert "3 (best kept" in repr(result)


def test_first_start_is_the_same_as_a_single_run():
    one, three = [VQA_myQLM(n_qubits=2, seed=1).run(VQE(hamiltonian="H2", max_iterations=15, n_starts=n)) for n in (1, 3)]
    assert three.start_energies[0] == pytest.approx(one.energy, abs=1e-6)
    assert three.energy <= one.energy + 1e-6


def test_one_start_is_the_default():
    result = VQA_myQLM(n_qubits=2, seed=1).run(VQE(hamiltonian="H2", max_iterations=15))
    assert result.start_energies == [result.energy]
    assert "Random Starts" not in repr(result)


@pytest.mark.parametrize("algorithm", [VQE, QAOA])
def test_wrong_n_starts_is_refused(algorithm):
    for n_starts in (0, -1, 1.5, "3", True, None):
        with pytest.raises(ValueError, match="n_starts must be a positive integer"):
            algorithm(n_starts=n_starts)
    with pytest.raises(ValueError, match="remove initial_point"):
        algorithm(n_starts=2, optimizer_options={"initial_point": [0.1, 0.2]})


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


@pytest.mark.parametrize("algorithm", [VQE, QAOA])
def test_unknown_optimizer_options_are_refused(algorithm):
    with pytest.raises(ValueError, match="Unknown optimizer_options"):
        algorithm(optimizer_options={"learning rate": 0.1})  # a typo: space instead of _


# engine settings, optimizer, optimizer_options, the names the warning must list ([] = no warning)
OPTION_CASES = [
    (dict(), "cobyla", {"learning_rate": 0.1}, ["learning_rate"]),
    (dict(), "cobyla", {"init_scale": 0.2}, ["init_scale"]),
    (dict(backend="pennylane"), "cobyla", {"init_scale": 0.2}, []),
    (dict(backend="pennylane"), "cobyla", {"learning_rate": 0.1, "init_scale": 0.2}, ["learning_rate"]),
    (dict(), "adam", {"learning_rate": 0.1, "init_scale": 0.2}, []),
]


@pytest.mark.parametrize("algorithm", ["VQE", "QAOA"])
@pytest.mark.parametrize("engine, optimizer, options, expected", OPTION_CASES)
def test_warning_names_unused_optimizer_options(algorithm, engine, optimizer, options, expected):
    if algorithm == "VQE":
        alg = VQE(hamiltonian="H2", optimizer=optimizer, max_iterations=20, optimizer_options=options)
        n_qubits = 2
    else:
        alg = QAOA(graph_size=3, optimizer=optimizer, max_iterations=20, optimizer_options=options)
        n_qubits = 3
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        result = VQA_myQLM(n_qubits=n_qubits, seed=1, **engine).run(alg)
    about_options = [str(w.message) for w in caught if "optimizer_options" in str(w.message)]
    if expected:
        assert len(about_options) == 1, about_options
        for name in options:
            assert (f"'{name}'" in about_options[0]) == (name in expected), about_options[0]
    else:
        assert about_options == []
    assert result.success
