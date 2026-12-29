"""
Variational Quantum Eigensolver (VQE)
====================================

Finds the ground state energy of a Hamiltonian using a parameterized ansatz circuit
and classical optimization.
"""

import math
import numbers

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
import pennylane as qml
from scipy.optimize import minimize
from scipy.sparse.linalg import eigsh
from qat.core import Observable, Term
from qat.interop.qiskit import qiskit_to_qlm
from openvqa.engine import (VQAResults, record_optimizer_metadata, warn_pennylane_path,
                            ADAM_OPTIONS, START_OPTIONS, check_n_starts,
                            check_optimizer_options, choose_max_iterations, measure_final_energy,
                            spsa_step, warn_unused_optimizer_options)
from openvqa.interop.pennylane import pennylane_ansatz_with_depth, weight_names
from openvqa.mathematical_tools.adam_optimizer import AdamOptimizer


class VQE:
    """
    Variational Quantum Eigensolver (VQE).
    
    Computes the ground state energy of a Hamiltonian using a variational ansatz.
    
    Parameters:
        hamiltonian (str): "ising" (a chain of any number of qubits, 2 or more), or the
            illustrative models "H2" (2 qubits) and "LiH" (4 qubits); override
            build_hamiltonian() for other Hamiltonians
        ansatz (str or function): An ansatz name (e.g. "ryrz", "RealAmplitudes",
            "StronglyEntanglingLayers"), or your own PennyLane function of the weights,
            which then needs weights_shape. PennyLane circuits run on both backends
        optimizer (str): Classical optimizer - "cobyla", "nelder-mead", "bfgs", "spsa" or "adam" (default: "cobyla")
        max_iterations (int): Maximum optimization iterations (default: 1000, or 100 for
            "adam" and "spsa", which always run every iteration)
        n_layers (int): Number of ansatz layers (default: 2)
        optimizer_options (dict): Adam's settings (learning_rate, beta1, beta2, epsilon,
            finite_diff_eps) and, on the PennyLane path, initial_point or init_scale;
            see README "Supported Optimizers". Unknown names are refused, and names
            that a run does not use give a warning.
        field (float): Strength h of the field in the "ising" model, any real number
            (default: 1.0). Refused for the other models, which have no field
        weights_shape (tuple): Shape of the weights your own PennyLane ansatz takes, e.g.
            (2, 4, 3) for qml.StronglyEntanglingLayers with 2 layers on 4 qubits
        n_starts (int): Number of random starting points to try (default: 1). The lowest
            energy is kept, which helps when the optimizer gets stuck
    
    Example:
        >>> algorithm = VQE(
        ...     hamiltonian="H2",
        ...     ansatz="RealAmplitudes",
        ...     optimizer="cobyla",
        ...     max_iterations=50
        ... )
        >>> results = engine.run(algorithm)
        >>> print(f"Energy: {results.energy:.10f}")
        
    Supported Optimizers:
        - "cobyla": Constrained Optimization BY Linear Approximation (default)
        - "nelder-mead": Nelder-Mead simplex algorithm
        - "bfgs": Broyden–Fletcher–Goldfarb–Shanno algorithm
        - "spsa": Simultaneous Perturbation Stochastic Approximation, for shots > 0 (myQLM only)
        - "adam": Adaptive Moment Estimation (gradient-based); currently runs on the
          PennyLane simulator, so the ansatz must be in SUPPORTED_ANSATZ_PENNYLANE
    """

    # Public, discoverable option lists (intended for notebooks / quick inspection)
    SUPPORTED_OPTIMIZERS = ("cobyla", "nelder-mead", "bfgs", "spsa", "adam")
    SUPPORTED_ANSATZ_INTERNAL = ("ryrz", "linear", "ry_chain")
    SUPPORTED_ANSATZ_QISKIT = ("RealAmplitudes", "EfficientSU2", "TwoLocal")
    # PennyLane templates, run as real PennyLane circuits on both backends
    SUPPORTED_ANSATZ_TEMPLATES = ("StronglyEntanglingLayers", "BasicEntanglerLayers", "RandomLayers")
    # Ansatze the PennyLane path (backend="pennylane" or optimizer="adam") can build, besides
    # your own PennyLane function
    SUPPORTED_ANSATZ_PENNYLANE = ("ryrz",) + SUPPORTED_ANSATZ_TEMPLATES
    
    def __init__(
        self,
        hamiltonian: str = "H2",
        ansatz: str = "ryrz",
        optimizer: str = "cobyla",
        max_iterations: int = None,
        n_layers: int = 2,
        optimizer_options: dict = None,
        field: float = None,
        weights_shape: tuple = None,
        n_starts: int = 1,
    ):
        self.hamiltonian_name = hamiltonian
        # Your own PennyLane function, or None for an ansatz given by name
        self.ansatz_function = ansatz if callable(ansatz) else None
        self.ansatz_name = getattr(ansatz, "__name__", "custom ansatz") if callable(ansatz) else ansatz
        self.optimizer_name = optimizer.lower()
        self.n_layers = n_layers
        self.optimizer_options = optimizer_options or {}
        
        # Validate optimizer choice
        if self.optimizer_name not in self.SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Optimizer '{optimizer}' not supported. Choose from: {list(self.SUPPORTED_OPTIMIZERS)}"
            )
        
        # Validate ansatz choice: an unknown name must not silently become another circuit
        if self.ansatz_function is not None:
            shape = (weights_shape,) if isinstance(weights_shape, int) else weights_shape
            if not isinstance(shape, (tuple, list)) or not shape or not all(
                isinstance(d, int) and not isinstance(d, bool) and d > 0 for d in shape
            ):
                raise ValueError(
                    "Your own PennyLane ansatz needs weights_shape, the shape of the weights it takes, "
                    f"e.g. (2, 4, 3); got {weights_shape!r}."
                )
            self.weights_shape = tuple(shape)
        elif weights_shape is not None:
            raise ValueError("weights_shape is for your own PennyLane ansatz only; named ansatze set their own.")
        known_ansatz = self.SUPPORTED_ANSATZ_INTERNAL + self.SUPPORTED_ANSATZ_QISKIT + self.SUPPORTED_ANSATZ_TEMPLATES
        ansatz_key = ansatz.lower() if isinstance(ansatz, str) else None
        if ansatz_key == "uccsd":
            raise ValueError(
                "Ansatz 'uccsd' was renamed to 'ry_chain': it is a simple illustrative circuit "
                "(X gates, then RY and CNOT), not a real UCCSD ansatz."
            )
        if self.ansatz_function is None and ansatz_key not in [a.lower() for a in known_ansatz]:
            raise ValueError(
                f"Ansatz {ansatz!r} not supported. Choose from: {list(known_ansatz)}, "
                "or pass your own PennyLane function"
            )
        if (self.optimizer_name == "adam" and self.ansatz_function is None
                and ansatz_key not in [a.lower() for a in self.SUPPORTED_ANSATZ_PENNYLANE]):
            raise ValueError(
                f"optimizer='adam' currently runs on the PennyLane simulator, which supports "
                f"ansatz in {list(self.SUPPORTED_ANSATZ_PENNYLANE)}; got {ansatz!r}."
            )
        self.max_iterations = choose_max_iterations(max_iterations, self.optimizer_name)
        check_optimizer_options(self.optimizer_options)
        check_n_starts(n_starts, self.optimizer_options)
        self.n_starts = n_starts
        
        if field is not None:
            if str(hamiltonian).lower() != "ising":
                raise ValueError(f"field applies to hamiltonian='ising' only, not to {hamiltonian!r}.")
            if isinstance(field, bool) or not isinstance(field, numbers.Real) or not math.isfinite(field):
                raise ValueError(f"field must be a finite real number, got {field!r}.")
        self.field = 1.0 if field is None else float(field)
        
        self.hamiltonian = None
        self.n_params = None
    
    def _build_h2_hamiltonian(self) -> Observable:
        """Build the H2-labelled illustrative 2-qubit model (exact minimum -0.5).
        
        Not a molecular Hamiltonian: there is no geometry or basis set behind it,
        so energies are in model units, not Hartree.
        """
        terms = [
            Term(0.5, [], []),
            Term(0.5, ["Z"], [0]),
            Term(0.5, ["Z"], [1]),
            Term(0.25, ["X", "X"], [0, 1]),
            Term(0.25, ["Y", "Y"], [0, 1]),
        ]
        return Observable(2, pauli_terms=terms, constant_coeff=0.0)
    
    def _build_lih_hamiltonian(self) -> Observable:
        """Build the LiH-labelled illustrative 4-qubit model (exact minimum -1.983153).
        
        Not a molecular Hamiltonian: there is no geometry or basis set behind it,
        so energies are in model units, not Hartree.
        """
        terms = [
            Term(-0.198, [], []),
            Term(0.396, ["Z"], [0]),
            Term(-0.396, ["Z"], [1]),
            Term(-0.396, ["Z"], [2]),
            Term(0.396, ["Z"], [3]),
            Term(0.099, ["Z", "Z"], [0, 1]),
            Term(0.099, ["Z", "Z"], [2, 3]),
            Term(0.025, ["X", "X"], [0, 1]),
            Term(0.025, ["Y", "Y"], [0, 1]),
            Term(0.025, ["X", "X"], [2, 3]),
            Term(0.025, ["Y", "Y"], [2, 3]),
        ]
        return Observable(4, pauli_terms=terms, constant_coeff=0.0)
    
    def _build_ising_hamiltonian(self, n_qubits: int) -> Observable:
        """Build the transverse-field Ising chain with open ends:
        H = -sum_i Z_i Z_(i+1) - field * sum_i X_i
        """
        terms = [Term(-1.0, ["Z", "Z"], [i, i + 1]) for i in range(n_qubits - 1)]
        terms += [Term(-self.field, ["X"], [i]) for i in range(n_qubits)]
        return Observable(n_qubits, pauli_terms=terms, constant_coeff=0.0)
    
    def _build_ansatz_ryrz(self, n_qubits: int, n_layers: int) -> QuantumCircuit:
        """Build RY-RZ parametric ansatz."""
        # Created in the order the gates use them, so each name matches its gate:
        # θ_q{qubit}_L{layer}_{gate}. myQLM orders parameters by name, and this
        # naming keeps the order (and so the optimization) of earlier versions.
        params = []
        for layer in range(n_layers):
            for gate in ("RY", "RZ"):
                for qubit in range(n_qubits):
                    params.append(Parameter(f"θ_q{qubit}_L{layer}_{gate}"))
        
        self.n_params = len(params)
        
        qc = QuantumCircuit(n_qubits)
        
        # Initial Hadamard
        for q in range(n_qubits):
            qc.h(q)
        
        # Parametric layers
        param_idx = 0
        for layer in range(n_layers):
            # RY rotations
            for q in range(n_qubits):
                qc.ry(params[param_idx], q)
                param_idx += 1
            
            # RZ rotations
            for q in range(n_qubits):
                qc.rz(params[param_idx], q)
                param_idx += 1
            
            # Entangling layer (CNOT chain)
            for q in range(n_qubits - 1):
                qc.cx(q, q + 1)
            qc.cx(n_qubits - 1, 0)  # Wrap around
        
        return qc, params
    
    def _build_ansatz_linear(self, n_qubits: int, n_layers: int) -> tuple:
        """Build linear parametric ansatz (RX layers with a CNOT chain)."""
        params = []
        for layer in range(n_layers):
            for qubit in range(n_qubits):
                params.append(Parameter(f"θ_{layer}_{qubit}"))
        
        self.n_params = len(params)
        
        qc = QuantumCircuit(n_qubits)
        
        # No initial Hadamard layer: RX acting on |+> only adds a phase,
        # which would leave every parameter without effect
        
        # Parametric layers
        param_idx = 0
        for layer in range(n_layers):
            for q in range(n_qubits):
                qc.rx(params[param_idx], q)
                param_idx += 1
            
            # Entangling CNOTs
            for q in range(n_qubits - 1):
                qc.cx(q, q + 1)
        
        return qc, params
    
    def _build_ansatz_ry_chain(self, n_qubits: int) -> tuple:
        """Build a simple illustrative circuit: X on the first half of the qubits,
        then one RY and one CNOT per qubit around a ring.
        
        It does not reach the minimum of the H2-labelled model, which makes it an
        example of an ansatz that cannot represent the answer.
        """
        params = [Parameter(f"t_{i}") for i in range(n_qubits)]
        self.n_params = len(params)
        
        qc = QuantumCircuit(n_qubits)
        
        # X on the first half of the qubits
        for q in range(n_qubits // 2):
            qc.x(q)
        
        # Add parameterized gates
        for i, param in enumerate(params):
            qc.ry(param, i % n_qubits)
            qc.cx(i % n_qubits, (i + 1) % n_qubits)
        
        return qc, params
    
    def build_ansatz(self, n_qubits: int) -> tuple:
        """Build the ansatz circuit."""
        if self.ansatz_name.lower() == "ryrz":
            qc, params = self._build_ansatz_ryrz(n_qubits, self.n_layers)
        elif self.ansatz_name.lower() == "linear":
            qc, params = self._build_ansatz_linear(n_qubits, self.n_layers)
        elif self.ansatz_name.lower() == "ry_chain":
            qc, params = self._build_ansatz_ry_chain(n_qubits)
        elif self.ansatz_name.lower() == "realamplitudes":
            from qiskit.circuit.library import RealAmplitudes
            qc = RealAmplitudes(n_qubits, reps=self.n_layers)
            params = list(qc.parameters)
            self.n_params = len(params)
        elif self.ansatz_name.lower() == "efficientsu2":
            from qiskit.circuit.library import EfficientSU2
            qc = EfficientSU2(n_qubits, reps=self.n_layers)
            params = list(qc.parameters)
            self.n_params = len(params)
        elif self.ansatz_name.lower() == "twolocal":
            from qiskit.circuit.library import TwoLocal
            # Without explicit blocks TwoLocal is an empty circuit with no parameters
            qc = TwoLocal(n_qubits, "ry", "cx", reps=self.n_layers)
            params = list(qc.parameters)
            self.n_params = len(params)
        else:
            raise ValueError(
                f"Ansatz {self.ansatz_name!r} is a PennyLane circuit; see pennylane_ansatz(). "
                "build_ansatz() builds Qiskit circuits only."
            )
        
        if self.n_params == 0:
            raise ValueError(f"Ansatz {self.ansatz_name!r} produced a circuit with no trainable parameters.")
        
        return qc, params
    
    def pennylane_ansatz(self, n_qubits: int):
        """The ansatz as a PennyLane function of the weights, and the weights' shape.
        
        Returns None for ansatze built in Qiskit (build_ansatz). The same PennyLane
        circuit runs on myQLM (with trainable variables) and on PennyLane.
        """
        if self.ansatz_function is not None:
            return self.ansatz_function, self.weights_shape
        wires = list(range(n_qubits))
        key = self.ansatz_name.lower()
        if key == "stronglyentanglinglayers":
            return (lambda w: qml.StronglyEntanglingLayers(w, wires=wires)), (self.n_layers, n_qubits, 3)
        if key == "basicentanglerlayers":
            return (lambda w: qml.BasicEntanglerLayers(w, wires=wires)), (self.n_layers, n_qubits)
        if key == "randomlayers":
            return (lambda w: qml.RandomLayers(w, wires=wires)), (self.n_layers, 3 * n_qubits)
        return None
    
    def build_hamiltonian(self, n_qubits: int) -> Observable:
        """Build the target Hamiltonian."""
        if self.hamiltonian_name.lower() == "h2":
            if n_qubits != 2:
                raise ValueError(
                    f"The H2 model uses exactly 2 qubits; got n_qubits={n_qubits}. Use VQA_myQLM(n_qubits=2)."
                )
            return self._build_h2_hamiltonian()
        elif self.hamiltonian_name.lower() == "lih":
            if n_qubits != 4:
                raise ValueError(
                    f"The LiH model uses exactly 4 qubits; got n_qubits={n_qubits}. Use VQA_myQLM(n_qubits=4)."
                )
            return self._build_lih_hamiltonian()
        elif self.hamiltonian_name.lower() == "ising":
            if n_qubits < 2:
                raise ValueError(f"The Ising chain needs at least 2 qubits; got n_qubits={n_qubits}.")
            return self._build_ising_hamiltonian(n_qubits)
        else:
            raise ValueError(f"Unknown Hamiltonian: {self.hamiltonian_name}")
    
    def exact_energy(self, n_qubits: int) -> float:
        """Exact lowest energy of this Hamiltonian, to compare a VQE result with.
        
        Computed classically from the full matrix, whose size doubles with each qubit,
        so it is limited to 14 qubits.
        """
        if n_qubits > 14:
            raise ValueError(f"exact_energy() is limited to 14 qubits; got n_qubits={n_qubits}.")
        observable = self.build_hamiltonian(n_qubits)
        if n_qubits <= 6:
            return float(np.linalg.eigvalsh(np.asarray(observable.to_matrix(sparse=False)))[0])
        return float(eigsh(observable.to_matrix(sparse=True), k=1, which="SA", return_eigenvectors=False)[0])
    
    def execute(self, engine, qpu) -> VQAResults:
        """Execute VQE algorithm."""
        # The QLM optimizer pipeline uses ScipyMinimizePlugin methods.
        # For Adam, use a direct PennyLane evaluation loop with the local AdamOptimizer.
        if self.optimizer_name == "adam":
            return self.execute_pennylane(engine)
        warn_unused_optimizer_options(self.optimizer_options, used=())

        results = VQAResults()
        results.optimizer_name = self.optimizer_name
        results.n_qubits = engine.n_qubits
        
        # Build components
        if engine.verbose:
            print(f"Building {self.hamiltonian_name} Hamiltonian...")
        self.hamiltonian = self.build_hamiltonian(engine.n_qubits)
        
        if engine.verbose:
            print(f"Building {self.ansatz_name} ansatz ({self.n_layers} layers)...")
        pennylane_circuit = self.pennylane_ansatz(engine.n_qubits)
        if pennylane_circuit is not None:
            # A PennyLane circuit, with its weights as myQLM variables
            qfunc, shape = pennylane_circuit
            qlm_circuit, results.circuit_depth = pennylane_ansatz_with_depth(qfunc, shape, range(engine.n_qubits))
        else:
            ansatz_circ, ansatz_params = self.build_ansatz(engine.n_qubits)
            # Convert to QLM. Decompose fully: a single decompose() turns RY into
            # Qiskit's R gate, which qiskit_to_qlm converts incorrectly.
            ansatz_circ = ansatz_circ.decompose(reps=10)
            results.circuit_depth = ansatz_circ.depth()  # depth of the circuit actually executed
            qlm_circuit = qiskit_to_qlm(ansatz_circ)
        
        # Create optimization job
        # nbshots=0 => exact expectation (deterministic simulator)
        # nbshots>0 => sampling (shot noise)
        nbshots = int(getattr(engine, "shots", 0) or 0)
        job = qlm_circuit.to_job(job_type="OBS", observable=self.hamiltonian, nbshots=nbshots)
        
        # Create optimizer
        optimizer = engine.create_optimizer(self.optimizer_name, self.max_iterations,
                                            step=spsa_step(self.hamiltonian, shared_angles=False),
                                            x0=engine.starting_angles(len(job.get_variables())))
        
        # Run optimization
        if engine.verbose:
            print(f"Running optimization with {self.optimizer_name}...")
        
        qpu_with_optimizer = optimizer | qpu
        result = qpu_with_optimizer.submit(job)
        
        results.energy = float(result.value)
        results.optimal_parameters = {name: float(v) for name, v in result.parameter_map.items()}
        results.backend = engine.executor_name
        results.shots = nbshots
        record_optimizer_metadata(results, result)
        if self.optimizer_name == "spsa" or nbshots > 0:
            measure_final_energy(results, qlm_circuit, self.hamiltonian, qpu)
        
        return results

    def execute_pennylane(self, engine) -> VQAResults:
        """Execute VQE using PennyLane (fallback path when backend is PennyLane)."""
        # A build_ansatz() override returns a Qiskit circuit for the myQLM path; the
        # PennyLane path builds its circuit itself and would silently not use it
        if type(self).build_ansatz is not VQE.build_ansatz:
            raise ValueError(
                "A custom build_ansatz() runs on the myQLM backend only; backend='pennylane' "
                "and optimizer='adam' build their circuit in PennyLane and would not use it."
            )
        warn_pennylane_path(engine, self.optimizer_name)
        used = ADAM_OPTIONS + START_OPTIONS if self.optimizer_name == "adam" else START_OPTIONS
        warn_unused_optimizer_options(self.optimizer_options, used)
        results = VQAResults()
        results.optimizer_name = self.optimizer_name
        # default.qubit is created without shots, so expectations are exact here
        results.backend = "PennyLane default.qubit"
        results.shots = 0
        n_qubits = engine.n_qubits

        # Build Hamiltonian as pennylane observable
        if engine.verbose:
            print(f"Building {self.hamiltonian_name} Hamiltonian (PennyLane)...")
        self.hamiltonian = self.build_hamiltonian(n_qubits)

        # Convert the QAT Observable term by term. Never substitute another
        # Hamiltonian: a failed conversion stops the run.
        pauli_ops = {'X': qml.PauliX, 'Y': qml.PauliY, 'Z': qml.PauliZ}
        try:
            # QAT folds identity terms into constant_coeff
            coeffs = [float(self.hamiltonian.constant_coeff)]
            ops = [qml.Identity(wires=0)]
            for term in self.hamiltonian.terms:
                coeffs.append(float(term.coeff))
                if len(term.op) == 0:
                    ops.append(qml.Identity(wires=0))
                else:
                    prod = pauli_ops[term.op[0]](term.qbits[0])
                    for p, w in zip(term.op[1:], term.qbits[1:]):
                        prod = prod @ pauli_ops[p](w)
                    ops.append(prod)
            hamiltonian_pl = qml.Hamiltonian(coeffs, ops)
        except Exception as exc:
            raise ValueError(
                f"Could not convert Hamiltonian {self.hamiltonian_name!r} to PennyLane; "
                "the requested problem was not executed."
            ) from exc
        
        # Only ryrz and PennyLane circuits can be built here; anything else raises
        # instead of silently running a different circuit.
        pennylane_circuit = self.pennylane_ansatz(n_qubits)
        ansatz_key = "pennylane" if pennylane_circuit is not None else self.ansatz_name.lower()
        if ansatz_key not in ("pennylane", "ryrz"):
            raise ValueError(
                f"Ansatz {self.ansatz_name!r} is not available on the PennyLane path "
                f"(backend='pennylane' or optimizer='adam'). Choose from: {list(self.SUPPORTED_ANSATZ_PENNYLANE)}"
            )
        weight_shape = pennylane_circuit[1] if pennylane_circuit else (self.n_layers, 2 * n_qubits)

        def ansatz_fn(params):
            weights = np.reshape(params, weight_shape)
            if pennylane_circuit is not None:
                pennylane_circuit[0](weights)
            else:
                # Same circuit as _build_ansatz_ryrz: Hadamards, then RY, RZ and a CNOT ring per layer
                for q in range(n_qubits):
                    qml.Hadamard(wires=q)
                for layer in range(self.n_layers):
                    for q in range(n_qubits):
                        qml.RY(weights[layer, q], wires=q)
                    for q in range(n_qubits):
                        qml.RZ(weights[layer, n_qubits + q], wires=q)
                    for q in range(n_qubits - 1):
                        qml.CNOT(wires=[q, q + 1])
                    qml.CNOT(wires=[n_qubits - 1, 0])

        n_params = int(np.prod(weight_shape))
        # Names for results.optimal_parameters, in the order of the flattened weights.
        # They are the same names as on the myQLM path.
        if ansatz_key == 'ryrz':
            param_names = [f"θ_q{q}_L{layer}_{gate}" for layer in range(self.n_layers)
                           for gate in ("RY", "RZ") for q in range(n_qubits)]
        else:
            param_names = weight_names(weight_shape)

        dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(dev)
        def circuit(params):
            # The ansatz starts from |0...0> (ryrz adds its own Hadamards),
            # matching the circuits built on the QLM path
            ansatz_fn(params)
            return qml.expval(hamiltonian_pl)

        # Minimise the energy of the PennyLane QNode
        def cost(p):
            return float(circuit(p))

        # All-zero angles can be a stationary point (the PennyLane templates then
        # prepare |0...0>, where every gradient of the H2 model vanishes), so
        # gradient-based optimizers (Adam, BFGS) cannot move. Start from small random
        # angles unless the caller provides an initial point, as QAOA does; np.random
        # is seeded by the engine.
        init_scale = float(self.optimizer_options.get("init_scale", 0.1))
        initial_point = self.optimizer_options.get("initial_point", None)
        if initial_point is None:
            x0 = engine.starting_angles(n_params)
            if x0 is None:
                x0 = init_scale * np.random.normal(size=n_params)
        else:
            x0 = np.array(initial_point, dtype=float)
            if x0.shape != (n_params,):
                raise ValueError(
                    f"initial_point must have shape ({n_params},), got {x0.shape}"
                )
        method = self.optimizer_name.lower()

        if method == "adam":
            learning_rate = float(self.optimizer_options.get("learning_rate", 0.01))
            beta1 = float(self.optimizer_options.get("beta1", 0.9))
            beta2 = float(self.optimizer_options.get("beta2", 0.999))
            epsilon = float(self.optimizer_options.get("epsilon", 1e-8))
            finite_diff_eps = float(self.optimizer_options.get("finite_diff_eps", 1e-6))

            optimizer = AdamOptimizer(
                learning_rate=learning_rate,
                beta1=beta1,
                beta2=beta2,
                epsilon=epsilon,
            )

            def finite_difference_grad(x: np.ndarray) -> np.ndarray:
                grad = np.zeros_like(x, dtype=float)
                for i in range(x.size):
                    x_fwd = np.array(x, dtype=float, copy=True)
                    x_bwd = np.array(x, dtype=float, copy=True)
                    x_fwd[i] += finite_diff_eps
                    x_bwd[i] -= finite_diff_eps
                    grad[i] = (cost(x_fwd) - cost(x_bwd)) / (2.0 * finite_diff_eps)
                return grad

            x = np.array(x0, dtype=float, copy=True)
            results.intermediate_energies = []
            results.n_evaluations = 0

            for _ in range(int(self.max_iterations)):
                energy = cost(x)
                results.intermediate_energies.append(float(energy))
                results.n_evaluations += 1

                grad = finite_difference_grad(x)
                # Count evaluations done inside finite_difference_grad
                results.n_evaluations += 2 * x.size
                x = optimizer.step(x, grad)

            final_energy = cost(x)
            results.n_evaluations += 1
            results.energy = float(final_energy)
            results.optimal_parameters = dict(zip(param_names, np.asarray(x, dtype=float).tolist()))
            # A fixed number of Adam steps is run; convergence is not tested
            results.n_qubits = n_qubits
            return results

        # Record every evaluation, as the myQLM path does
        def tracked_cost(p):
            value = cost(p)
            results.intermediate_energies.append(value)
            return value

        res = minimize(
            tracked_cost,
            x0,
            method=method.upper() if method in ["cobyla", "nelder-mead"] else None,
            options={"maxiter": self.max_iterations},
        )

        results.energy = float(res.fun)
        results.optimal_parameters = dict(zip(param_names, np.asarray(res.x, dtype=float).tolist()))
        results.convergence = bool(res.success)
        results.n_evaluations = len(results.intermediate_energies)
        results.n_qubits = n_qubits
        return results
