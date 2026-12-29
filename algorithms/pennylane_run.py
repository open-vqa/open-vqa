"""Optimize a circuit on PennyLane: the part that VQE and QAOA share."""

import numpy as np
import pennylane as qml
from scipy.optimize import minimize

from openvqa.engine import VQAResults
from openvqa.mathematical_tools.adam_optimizer import AdamOptimizer


def optimize_on_pennylane(engine, algorithm, circuit, hamiltonian, n_qubits, angle_names) -> VQAResults:
    """Find the angles with the lowest energy, with exact energies.
    
    circuit is a function of the angles (a flat array) that applies the gates, and
    angle_names names the angles in the same order.
    """
    options = algorithm.optimizer_options
    results = VQAResults()
    results.optimizer_name = algorithm.optimizer_name
    results.n_qubits = n_qubits
    results.backend = "PennyLane lightning.qubit"
    results.shots = 0  # no shots: exact expectation values

    # Drawn before the simulator is made, which uses random numbers of its own.
    # Not all zero: gradients can vanish there, and the optimizer would not move.
    n_params = len(angle_names)
    x = options.get("initial_point")
    if x is None:
        x = engine.starting_angles(n_params)
    if x is None:
        x = float(options.get("init_scale", 0.1)) * np.random.normal(size=n_params)
    x = np.array(x, dtype=float)
    if x.shape != (n_params,):
        raise ValueError(f"initial_point must have shape ({n_params},), got {x.shape}")

    @qml.qnode(qml.device("lightning.qubit", wires=n_qubits))
    def energy_of(angles):
        circuit(angles)
        return qml.expval(hamiltonian)

    def energy(x):  # records every evaluation, as the myQLM path does
        results.intermediate_energies.append(float(energy_of(np.asarray(x))))
        return results.intermediate_energies[-1]

    # The exact gradient costs about as much as a few energies, whatever the number of angles
    def exact_gradient(x):
        return np.array(qml.grad(energy_of)(qml.numpy.array(x, requires_grad=True)))

    def finite_differences(x):
        eps = float(options.get("finite_diff_eps", 1e-6))
        return np.array([float(energy_of(x + step) - energy_of(x - step)) / (2 * eps)
                         for step in eps * np.eye(n_params)])

    gradient = exact_gradient
    if algorithm.optimizer_name in ("adam", "bfgs"):
        energy_of(x)  # a mistake in the circuit is reported here
        try:
            exact_gradient(x)
        except Exception:  # e.g. float(w[0]) or math.sin(w[0]) in the user's own circuit
            gradient = finite_differences

    if algorithm.optimizer_name == "adam":
        adam = AdamOptimizer(**{name: float(options[name]) for name in
                                ("learning_rate", "beta1", "beta2", "epsilon") if name in options})
        for _ in range(algorithm.max_iterations):  # always all the steps; convergence is not tested
            energy(x)
            x = adam.step(x, gradient(x))
        results.energy = energy(x)
    else:
        found = minimize(energy, x, method=algorithm.optimizer_name,
                         jac=gradient if algorithm.optimizer_name == "bfgs" else None,
                         options={"maxiter": algorithm.max_iterations})
        x, results.energy, results.convergence = found.x, float(found.fun), bool(found.success)

    results.optimal_parameters = dict(zip(angle_names, np.asarray(x, dtype=float).tolist()))
    results.n_evaluations = len(results.intermediate_energies)
    return results
