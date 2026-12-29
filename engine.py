"""
VQA Engine: Core execution engine for variational quantum algorithms
====================================================================

This module provides the main VQA_myQLM class that orchestrates quantum circuit
execution, optimization, and result collection across different backends.
"""

import ast
import numbers
import re
import time
import warnings
import numpy as np
from typing import Optional
from qat.qpus import get_default_qpu
from qat.plugins import ScipyMinimizePlugin, SPSAMinimizePlugin


class VQAResults:
    """Container for VQA execution results with scientific output formatting.
    
    Diagnostics that were not measured stay ``None`` and are displayed as
    "Not reported" / "Not assessed", never as a successful check.
    """
    
    def __init__(self):
        self.energy: float = None
        self.energy_error: Optional[float] = None
        self.optimal_parameters: np.ndarray = None
        self.n_qubits: int = None
        self.circuit_depth: int = None
        self.n_evaluations: int = None
        self.convergence: Optional[bool] = None
        self.wall_time: float = 0.0
        self.backend: str = None
        self.shots: int = None
        self.optimizer_name: str = None
        self.intermediate_energies: list = []
        self.start_energies: list = []
        self.best_split: Optional[list] = None  # QAOA's MaxCut only: the group (0 or 1) of each node
        self.best_cut: Optional[float] = None
        self.success: bool = False
        self.error: str = None
    
    def __repr__(self) -> str:
        """Print results in a formatted table."""
        def shown(value, missing="Not reported"):
            return missing if value is None else value
        
        if self.shots is None:
            shots = "Not reported"
        else:
            shots = "0 (exact expectation)" if self.shots == 0 else f"{self.shots} (sampled)"
        
        energy = "" if self.energy is None else f"{self.energy:.10f}"
        if energy and self.shots and self.energy_error is not None:
            energy += f" +/- {self.energy_error:.4f}"
        
        starts = ""
        if len(self.start_energies) > 1:
            starts = (f"{len(self.start_energies)} (best kept; energies {min(self.start_energies):.4f} "
                      f"to {max(self.start_energies):.4f})")
        
        lines = [
            "\n" + "=" * 70,
            "VQA OPTIMIZATION RESULTS",
            "=" * 70,
            f"Status                       : {'Completed' if self.success else 'Failed'}",
            f"Error                        : {self.error}" if self.error else "",
            f"Objective Value (energy)     : {energy}" if energy else "",
            f"Optimal Parameters           : {self.optimal_parameters}",
            f"Best Split Found             : {self.best_split} (cut {self.best_cut:g})" if self.best_split else "",
            f"Number of Qubits             : {self.n_qubits}",
            f"Circuit Depth                : {shown(self.circuit_depth, 'Not measured')}",
            f"Optimizer                    : {self.optimizer_name}",
            f"Function Evaluations         : {shown(self.n_evaluations)}",
            f"Random Starts                : {starts}" if starts else "",
            f"Shots                        : {shots}",
            f"Execution Time (s)           : {self.wall_time:.2f}",
            f"Backend Used                 : {shown(self.backend)}",
            "=" * 70,
        ]
        return plain_text("\n".join([line for line in lines if line]))


def plain_text(text: str) -> str:
    """Spell text in ASCII ("θ_0" becomes "theta_0"), so that it prints everywhere.
    
    Windows uses an older encoding for output that is piped or written to a log file,
    where printing "θ" stops the program with a UnicodeEncodeError.
    """
    for letter, name in (("θ", "theta"), ("γ", "gamma"), ("β", "beta"), ("φ", "phi"), ("λ", "lambda")):
        text = text.replace(letter, name)
    return text.encode("ascii", "backslashreplace").decode("ascii")


def record_optimizer_metadata(results: VQAResults, qlm_result) -> None:
    """Fill evaluation count, energy history and convergence from a myQLM optimizer result.
    
    myQLM's ScipyMinimizePlugin stores the energy of every evaluation in
    ``meta_data["optimization_trace"]`` and scipy's report (including
    ``success``) in ``meta_data["optimizer_data"]``. Anything missing stays None.
    """
    meta = getattr(qlm_result, "meta_data", None) or {}
    trace = meta.get("optimization_trace")
    if trace:
        try:
            results.intermediate_energies = [float(v) for v in ast.literal_eval(trace)]
            results.n_evaluations = len(results.intermediate_energies)
        except (ValueError, SyntaxError, TypeError):
            pass
    match = re.search(r"success:\s*(True|False)", meta.get("optimizer_data") or "")
    if match:
        results.convergence = match.group(1) == "True"


def warn_pennylane_path(engine, optimizer_name: str) -> None:
    """Warn when the PennyLane path runs something other than what the engine asked for.
    
    The PennyLane path runs on lightning.qubit with exact expectation values. It is
    used for backend="pennylane" and for optimizer="adam" on any backend.
    """
    changes = []
    if not engine.is_pennylane:
        changes.append(
            f"optimizer='{optimizer_name}' runs on PennyLane lightning.qubit, not on the "
            f"requested myQLM backend ({engine.executor_name})"
        )
    if engine.shots > 0:
        changes.append(
            f"shots={engine.shots} is ignored: the PennyLane path computes exact "
            "expectation values (results.shots is 0)"
        )
    if changes:
        warnings.warn("; ".join(changes) + ".", UserWarning, stacklevel=3)


# optimizer_options names and the runs that use them (README: "Supported Optimizers")
ADAM_OPTIONS = ("learning_rate", "beta1", "beta2", "epsilon", "finite_diff_eps")
START_OPTIONS = ("initial_point", "init_scale")  # starting angles on the PennyLane path


def check_optimizer_options(optimizer_options) -> None:
    """Refuse option names that no run uses: a typo would otherwise be ignored silently."""
    if not isinstance(optimizer_options, dict):
        raise ValueError(f"optimizer_options must be a dict, got {optimizer_options!r}.")
    unknown = sorted(set(optimizer_options) - set(ADAM_OPTIONS + START_OPTIONS))
    if unknown:
        raise ValueError(
            f"Unknown optimizer_options {unknown}. Choose from: {list(ADAM_OPTIONS + START_OPTIONS)}"
        )


def choose_max_iterations(max_iterations, optimizer_name: str) -> int:
    """The largest number of iterations: the given one, or a default that suits the optimizer.
    
    COBYLA, Nelder-Mead and BFGS stop by themselves, so their limit can be high. Adam and
    SPSA always run every iteration.
    """
    if max_iterations is None:
        return 100 if optimizer_name in ("adam", "spsa") else 1000
    if (isinstance(max_iterations, bool) or not isinstance(max_iterations, numbers.Integral)
            or max_iterations < 1):
        raise ValueError(f"max_iterations must be a positive integer, got {max_iterations!r}.")
    return max_iterations


def check_n_starts(n_starts, optimizer_options: dict) -> None:
    """Refuse a wrong number of starts, and several starts from the same angles."""
    if isinstance(n_starts, bool) or not isinstance(n_starts, numbers.Integral) or n_starts < 1:
        raise ValueError(f"n_starts must be a positive integer, got {n_starts!r}.")
    if n_starts > 1 and optimizer_options.get("initial_point") is not None:
        raise ValueError("n_starts > 1 needs random starting angles: remove initial_point from optimizer_options.")


def warn_unused_optimizer_options(optimizer_options: dict, used: tuple) -> None:
    """Warn about optimizer_options that this run does not use."""
    unused = sorted(set(optimizer_options) - set(used))
    if unused:
        warnings.warn(
            f"optimizer_options {unused} are ignored in this run: Adam's settings apply to "
            "optimizer='adam' only, and initial_point and init_scale to backend='pennylane' "
            "or optimizer='adam' only.",
            UserWarning, stacklevel=3,
        )


def spsa_step(observable, shared_angles: bool) -> float:
    """SPSA step length for this Hamiltonian, so that its energy scale does not matter.
    
    In VQE each angle drives one gate, so the largest coefficient sets the scale. In
    QAOA every angle is shared by all edges or nodes, so all the coefficients count.
    """
    sizes = [abs(term.coeff) for term in observable.terms if len(term.op) > 0]
    scale = (sum(sizes) if shared_angles else max(sizes)) if sizes else 0
    return 1.0 / scale if scale > 0 else 1.0


# With shots, how many times the energy is measured again at the final angles
FINAL_MEASUREMENTS = 10


def measure_final_energy(results: VQAResults, circuit, observable, qpu) -> None:
    """Replace results.energy by the energy measured again at results.optimal_parameters.
    
    With shots, an optimizer reports the lowest of its noisy energies, which is mostly
    luck and so usually too low. The average of FINAL_MEASUREMENTS new measurements is
    used instead, with its standard error in results.energy_error. (The error that myQLM
    itself reports is many times smaller than the real spread, so it is not used.)
    
    myQLM's SPSA reports the energy of a shifted trial point, so its energy is computed
    again without shots too.
    """
    job = circuit.bind_variables(results.optimal_parameters).to_job(
        job_type="OBS", observable=observable, nbshots=results.shots)
    repeats = FINAL_MEASUREMENTS if results.shots > 0 else 1
    energies = [float(qpu.submit(job).value) for _ in range(repeats)]
    results.energy = float(np.mean(energies))
    if repeats > 1:
        results.energy_error = float(np.std(energies, ddof=1) / np.sqrt(repeats))
    results.intermediate_energies.extend(energies)
    results.n_evaluations = len(results.intermediate_energies)


def _executor_name(qpu) -> str:
    """Name the simulator at the bottom of a myQLM plugin stack."""
    for _ in range(10):
        inner = getattr(qpu, "qpu", None)
        if inner is None:
            break
        qpu = inner
    return f"myQLM {type(qpu).__module__}.{type(qpu).__name__}"


class VQA_myQLM:
    """
    Main VQA Engine using myQLM (QLM) backend.
    
    This class manages quantum circuit execution, optimization, and result tracking
    for variational quantum algorithms.
    
    Parameters:
        n_qubits (int): Number of qubits to allocate
        backend (str): "qat.simulators.qubit" (default myQLM simulator) or
            "pennylane" (PennyLane lightning.qubit); see SUPPORTED_BACKENDS
        shots (int): Number of measurement shots, 0 for exact expectation values
            (default: 0; applied on the myQLM path). Use e.g. 1000 to add the
            sampling noise of real hardware.
        seed (int): Random seed for reproducibility (default: None)
        verbose (bool): Enable verbose output (default: False)
        raise_on_error (bool): Re-raise errors from run() (default: True). If
            False, run() returns a failed VQAResults with the message in ``error``.
    
    Example:
        >>> engine = VQA_myQLM(n_qubits=2, seed=42)
        >>> from openvqa.algorithms import VQE
        >>> algorithm = VQE(hamiltonian="H2", ansatz="ryrz")
        >>> results = engine.run(algorithm)
    """
    
    SUPPORTED_BACKENDS = ("qat.simulators.qubit", "pennylane")
    
    def __init__(
        self,
        n_qubits: int = 4,
        backend: str = "qat.simulators.qubit",
        shots: int = 0,
        seed: Optional[int] = None,
        verbose: bool = False,
        raise_on_error: bool = True,
    ):
        # Validate inputs before anything is built or submitted
        if not isinstance(backend, str) or backend.lower() not in self.SUPPORTED_BACKENDS:
            raise ValueError(
                f"Unsupported backend {backend!r}. Choose from: {list(self.SUPPORTED_BACKENDS)}. "
                "No job was submitted."
            )
        if isinstance(n_qubits, bool) or not isinstance(n_qubits, int) or n_qubits < 1:
            raise ValueError(f"n_qubits must be a positive integer, got {n_qubits!r}.")
        if isinstance(shots, bool) or not isinstance(shots, int) or shots < 0:
            raise ValueError(f"shots must be a non-negative integer (0 = exact expectation), got {shots!r}.")
        
        self.n_qubits = n_qubits
        self.backend_name = backend
        self.is_pennylane = backend.lower() == "pennylane"
        self.shots = shots
        self.seed = seed
        self.verbose = verbose
        self.raise_on_error = raise_on_error
        self._extra_start = False  # True while run() tries a second or later start
        
        # Initialize QPU (used for non-PennyLane backends)
        self.qpu = None if self.is_pennylane else get_default_qpu()
        # Simulator that actually runs the jobs, reported in the results
        self.executor_name = "PennyLane lightning.qubit" if self.is_pennylane else _executor_name(self.qpu)
        
        if seed is not None:
            np.random.seed(seed)
        
        if verbose:
            print("VQA Engine initialized")
            print(f"  Qubits: {n_qubits}")
            print(f"  Backend: {backend} ({self.executor_name})")
            print(f"  Shots: {shots}")
            if seed:
                print(f"  Seed: {seed}")
    
    def run(self, algorithm) -> VQAResults:
        """
        Execute a VQA algorithm.
        
        Parameters:
            algorithm: A VQA algorithm instance (VQE or QAOA)
        
        Returns:
            VQAResults: Results object containing energy, parameters, metrics
        """
        if self.verbose:
            print(f"\n{'=' * 70}")
            print(f"Executing {algorithm.__class__.__name__} algorithm")
            print(f"{'=' * 70}")
        
        start_time = time.time()
        
        try:
            if self.is_pennylane and getattr(algorithm, "optimizer_name", None) == "spsa":
                raise ValueError(
                    "optimizer='spsa' runs on the myQLM backend only: it is made for runs with "
                    "shots > 0, which the PennyLane path does not use."
                )
            starts = []
            for i in range(getattr(algorithm, "n_starts", 1)):
                self._extra_start = i > 0
                starts.append(self._run_once(algorithm))
            self._extra_start = False
            results = min(starts, key=lambda r: r.energy)
            results.start_energies = [r.energy for r in starts]
            if hasattr(algorithm, "add_best_split"):
                algorithm.add_best_split(results)
            # results.backend and results.shots are set by the execution path
            # that actually ran (e.g. optimizer="adam" runs on PennyLane)
            results.wall_time = time.time() - start_time
            results.success = True
            if results.shots == 0:
                results.energy_error = 0.0  # exact expectation values
            
            if self.verbose:
                print(results)
            
            return results
        
        except Exception as e:
            if self.raise_on_error:
                raise
            print(plain_text(f"Error during execution: {e}"))
            results = VQAResults()
            results.success = False
            results.error = f"{type(e).__name__}: {e}"
            results.wall_time = time.time() - start_time
            return results
    
    def _run_once(self, algorithm) -> VQAResults:
        """One optimization, from one starting point."""
        # backend="pennylane" runs the algorithm's PennyLane path; otherwise myQLM
        if self.is_pennylane and hasattr(algorithm, 'execute_pennylane'):
            return algorithm.execute_pennylane(self)
        return algorithm.execute(self, self.qpu)
    
    def starting_angles(self, n_params: int):
        """Random starting angles for the second and later starts; None for the first.
        
        The first start uses the usual small angles (myQLM draws them between 0 and 1).
        Those can all lead to the same wrong minimum, so the others use the full circle.
        """
        return np.random.uniform(0, 2 * np.pi, n_params) if self._extra_start else None
    
    def create_optimizer(self, optimizer_name: str = "cobyla", max_iterations: int = 100,
                         step: float = 1.0, x0=None):
        """
        Create an optimizer plugin for QLM.
        
        Parameters:
            optimizer_name (str): Name of optimizer (cobyla, nelder-mead, bfgs, spsa)
            max_iterations (int): Maximum number of iterations
            step (float): Step length of SPSA (see spsa_step); the others do not use it
            x0 (array): Starting angles; None lets myQLM draw them
        
        Returns:
            Optimizer plugin for QLM
        """
        optimizer_name_lower = optimizer_name.lower()
        
        if optimizer_name_lower in ["cobyla", "nelder-mead", "bfgs"]:
            return ScipyMinimizePlugin(
                method=optimizer_name_lower,
                tol=1e-6,
                options={"maxiter": max_iterations},
                x0=x0
            )
        elif optimizer_name_lower == "spsa":
            # c is the shift between the two energies compared in each iteration. myQLM's
            # default, 0.01, gives a difference far smaller than the noise of 1000 shots.
            return SPSAMinimizePlugin(maxiter=max_iterations, a=step, c=0.2, x0=x0)
        else:
            raise ValueError(f"Unknown optimizer: {optimizer_name}")
