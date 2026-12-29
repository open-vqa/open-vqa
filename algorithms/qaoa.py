"""
Quantum Approximate Optimization Algorithm (QAOA)
================================================

Solves combinatorial optimization problems using parameterized quantum circuits.
"""

import numpy as np
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter
import networkx as nx
from qat.core import Observable, Term
from qat.interop.qiskit import qiskit_to_qlm
from openvqa.engine import (VQAResults, record_optimizer_metadata, warn_pennylane_path,
                            ADAM_OPTIONS, START_OPTIONS, check_n_starts,
                            check_optimizer_options, choose_max_iterations, measure_final_energy,
                            spsa_step, warn_unused_optimizer_options)
from openvqa.mathematical_tools.adam_optimizer import AdamOptimizer
import pennylane as qml
from scipy.optimize import minimize


class QAOA:
    """Quantum Approximate Optimization Algorithm (QAOA).
    
    Approximately solves MaxCut and similar combinatorial optimization problems.
    
    Parameters:
        problem (str): Problem type; "maxcut" is currently the only one
        graph_size (int): Number of graph nodes, which is the number of qubits;
            the engine needs the same n_qubits
        optimizer (str): Classical optimizer - "cobyla", "nelder-mead", "bfgs", "spsa" or "adam" (default: "cobyla")
        max_iterations (int): Maximum optimization iterations (default: 1000, or 100 for
            "adam" and "spsa", which always run every iteration)
        p (int): QAOA depth: the number of layers, each a problem layer built from the
            graph and a mixer layer (default: 1)
        optimizer_options (dict): Adam's settings (learning_rate, beta1, beta2, epsilon,
            finite_diff_eps) and, on the PennyLane path, initial_point or init_scale;
            see README "Supported Optimizers". Unknown names are refused, and names
            that a run does not use give a warning.
        n_starts (int): Number of random starting points to try (default: 1). The lowest
            energy is kept, which helps when the optimizer gets stuck
    
    Example:
        >>> algorithm = QAOA(
        ...     problem="maxcut",
        ...     graph_size=4,
        ...     optimizer="cobyla",
        ...     p=2,
        ... )
        >>> results = engine.run(algorithm)
        >>> print(f"Expected cut: {-results.energy:.4f}")
        
    MaxCut convention:
        The minimised observable is H = -C, where C is the cut value, so
        ``results.energy`` is minus the expected cut. Assign ``algorithm.graph``
        (nodes labelled 0..graph_size-1) before running to use a fixed graph;
        otherwise a random weighted complete graph is generated.
        
    Supported Optimizers:
        - "cobyla": Constrained Optimization BY Linear Approximation (default)
        - "nelder-mead": Nelder-Mead simplex algorithm
        - "bfgs": Broyden–Fletcher–Goldfarb–Shanno algorithm
        - "spsa": Simultaneous Perturbation Stochastic Approximation, for shots > 0 (myQLM only)
        - "adam": Adaptive Moment Estimation (gradient-based)
    """

    # Public, discoverable option lists (intended for notebooks / quick inspection)
    SUPPORTED_OPTIMIZERS = ("cobyla", "nelder-mead", "bfgs", "spsa", "adam")
    SUPPORTED_PROBLEMS = ("maxcut",)
    
    def __init__(
        self,
        problem: str = "maxcut",
        graph_size: int = 4,
        optimizer: str = "cobyla",
        max_iterations: int = None,
        p: int = 1,
        optimizer_options: dict = None,
        n_starts: int = 1,
    ):
        self.problem = problem
        self.graph_size = graph_size
        self.optimizer_name = optimizer.lower()
        self.p = p  # QAOA depth
        self.optimizer_options = optimizer_options or {}
        
        # Validate optimizer choice
        if self.optimizer_name not in self.SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"Optimizer '{optimizer}' not supported. Choose from: {list(self.SUPPORTED_OPTIMIZERS)}"
            )
        
        # Check the other settings here too, so a typo fails now and not at run()
        if not isinstance(problem, str) or problem.lower() not in self.SUPPORTED_PROBLEMS:
            raise ValueError(f"Problem {problem!r} not supported. Choose from: {list(self.SUPPORTED_PROBLEMS)}")
        if isinstance(graph_size, bool) or not isinstance(graph_size, int) or graph_size < 2:
            raise ValueError(f"graph_size must be an integer of at least 2, got {graph_size!r}.")
        if isinstance(p, bool) or not isinstance(p, int) or p < 1:
            raise ValueError(f"p (the number of QAOA layers) must be a positive integer, got {p!r}.")
        self.max_iterations = choose_max_iterations(max_iterations, self.optimizer_name)
        check_optimizer_options(self.optimizer_options)
        check_n_starts(n_starts, self.optimizer_options)
        self.n_starts = n_starts
        
        self.graph = None
        self.n_params = None  # Will be set when building circuit
    
    def _create_maxcut_graph(self, n_nodes: int) -> nx.Graph:
        """Create a random MaxCut problem graph."""
        G = nx.complete_graph(n_nodes)
        # Add random weights to edges
        for u, v in G.edges():
            G[u][v]['weight'] = np.random.uniform(0.5, 2.0)
        return G
    
    def _build_maxcut_circuit(self, graph: nx.Graph, p: int) -> tuple:
        """Build QAOA circuit for MaxCut problem."""
        n_qubits = len(graph.nodes())
        
        # The QAOA circuit, built from the graph
        params = []
        
        # Create parameters: gamma (problem) and beta (mixer) for each layer
        for layer in range(p):
            params.append(Parameter(f"γ_{layer}"))  # Problem Hamiltonian
            params.append(Parameter(f"β_{layer}"))  # Mixer Hamiltonian
        
        qc = QuantumCircuit(n_qubits)
        
        # Start in the uniform superposition
        for q in range(n_qubits):
            qc.h(q)
        
        # QAOA layers
        param_idx = 0
        for layer in range(p):
            gamma = params[param_idx]
            beta = params[param_idx + 1]
            param_idx += 2
            
            # Problem Hamiltonian: exp(-i*gamma*w/2*Z_u*Z_v) on each edge
            # (the constant term of H only adds a global phase)
            for u, v in graph.edges():
                angle = gamma * graph[u][v].get('weight', 1.0)
                qc.cx(u, v)
                qc.rz(angle, v)
                qc.cx(u, v)
            
            # Mixer Hamiltonian: X rotations (RX)
            for q in range(n_qubits):
                qc.rx(2 * beta, q)
        
        return qc, params
    
    def _build_maxcut_observable(self, graph: nx.Graph) -> Observable:
        """Build MaxCut objective as observable H = -C, so energy = -(cut value)."""
        terms = []
        constant = 0.0
        
        for u, v in graph.edges():
            weight = graph[u][v].get('weight', 1.0)
            # Cut value: C = sum_{edges} w/2 * (1 - Z_u*Z_v)
            # Minimise:  H = -C = sum_{edges} w/2 * Z_u*Z_v - sum_{edges} w/2
            terms.append(Term(weight / 2, ["Z", "Z"], [u, v]))
            constant -= weight / 2
        
        return Observable(len(graph.nodes()), pauli_terms=terms, constant_coeff=constant)
    
    def _check_engine_qubits(self, engine) -> None:
        """Each graph node is one qubit, so the engine must have graph_size qubits."""
        if engine.n_qubits != self.graph_size:
            raise ValueError(
                f"QAOA with graph_size={self.graph_size} uses {self.graph_size} qubits; got "
                f"n_qubits={engine.n_qubits}. Use VQA_myQLM(n_qubits={self.graph_size})."
            )
    
    def _get_graph(self) -> nx.Graph:
        """Return the problem graph, generating a random one only if none was assigned."""
        if self.graph is None:
            self.graph = self._create_maxcut_graph(self.graph_size)
        
        # On a multigraph, graph[u][v] holds the parallel edges, not the weight
        if self.graph.is_multigraph():
            raise ValueError(
                "algorithm.graph must be a simple graph such as nx.Graph: the weights of repeated "
                "edges would be lost. Join them into one edge with the sum of their weights."
            )
        loops = list(nx.selfloop_edges(self.graph))
        if loops:
            raise ValueError(f"Graph edges {loops} connect a node to itself, so they can never be cut. Remove them.")
        nodes = sorted(self.graph.nodes())
        if nodes != list(range(len(nodes))):
            raise ValueError(
                f"Graph nodes must be labelled 0..{len(nodes) - 1} to match qubit indices, "
                f"got {nodes}. Relabel with nx.convert_node_labels_to_integers(graph)."
            )
        if len(nodes) != self.graph_size:
            raise ValueError(
                f"Graph has {len(nodes)} nodes but graph_size={self.graph_size}."
            )
        return self.graph
    
    def build_circuit(self) -> tuple:
        """Build QAOA circuit for the specified problem."""
        if self.problem.lower() == "maxcut":
            qc, params = self._build_maxcut_circuit(self._get_graph(), self.p)
            self.n_params = len(params)
            return qc, params
        else:
            raise ValueError(f"Unsupported problem: {self.problem}")
    
    def build_observable(self) -> Observable:
        """Build objective function as Observable."""
        if self.problem.lower() == "maxcut":
            return self._build_maxcut_observable(self._get_graph())
        else:
            raise ValueError(f"Unsupported problem: {self.problem}")
    
    def execute(self, engine, qpu) -> VQAResults:
        """Execute QAOA algorithm."""
        self._check_engine_qubits(engine)
        # The QLM optimizer pipeline uses ScipyMinimizePlugin methods.
        # For Adam, use a direct PennyLane evaluation loop with the local AdamOptimizer.
        if self.optimizer_name == "adam":
            return self.execute_pennylane(engine)
        warn_unused_optimizer_options(self.optimizer_options, used=())

        results = VQAResults()
        results.optimizer_name = self.optimizer_name
        results.n_qubits = self.graph_size
        
        # Build circuit and observable
        if engine.verbose:
            print(f"Building QAOA circuit for {self.problem} (p={self.p})...")
        
        qaoa_circuit, qaoa_params = self.build_circuit()
        observable = self.build_observable()
        
        # Convert to QLM. Decompose fully: a partial decomposition leaves gates
        # that qiskit_to_qlm converts incorrectly.
        qaoa_circuit = qaoa_circuit.decompose(reps=10)
        results.circuit_depth = qaoa_circuit.depth()  # depth of the circuit actually executed
        qlm_circuit = qiskit_to_qlm(qaoa_circuit)
        
        # Create job
        nbshots = int(getattr(engine, "shots", 0) or 0)
        job = qlm_circuit.to_job(job_type="OBS", observable=observable, nbshots=nbshots)
        
        # Create optimizer
        optimizer = engine.create_optimizer(self.optimizer_name, self.max_iterations,
                                            step=spsa_step(observable, shared_angles=True),
                                            x0=engine.starting_angles(len(job.get_variables())))
        
        # Run optimization
        if engine.verbose:
            print(f"Running QAOA optimization with {self.optimizer_name}...")
        
        qpu_with_optimizer = optimizer | qpu
        result = qpu_with_optimizer.submit(job)
        
        results.energy = float(result.value)
        results.optimal_parameters = {name: float(v) for name, v in result.parameter_map.items()}
        results.backend = engine.executor_name
        results.shots = nbshots
        record_optimizer_metadata(results, result)
        if self.optimizer_name == "spsa" or nbshots > 0:
            measure_final_energy(results, qlm_circuit, observable, qpu)
        
        return results

    def execute_pennylane(self, engine) -> VQAResults:
        """Execute QAOA using PennyLane when engine backend is PennyLane."""
        # The PennyLane path builds the MaxCut problem itself and would silently solve
        # that instead of a problem given by overriding these methods
        for method in ("build_circuit", "build_observable"):
            if getattr(type(self), method) is not getattr(QAOA, method):
                raise ValueError(
                    f"A custom {method}() runs on the myQLM backend only; backend='pennylane' "
                    "and optimizer='adam' build MaxCut in PennyLane and would not use it."
                )
        self._check_engine_qubits(engine)
        warn_pennylane_path(engine, self.optimizer_name)
        used = ADAM_OPTIONS + START_OPTIONS if self.optimizer_name == "adam" else START_OPTIONS
        warn_unused_optimizer_options(self.optimizer_options, used)
        results = VQAResults()
        results.optimizer_name = self.optimizer_name
        # default.qubit is created without shots, so expectations are exact here
        results.backend = "PennyLane default.qubit"
        results.shots = 0
        n_qubits = self.graph_size

        if engine.verbose:
            print(f"Building QAOA circuit for {self.problem} (PennyLane)...")

        # build graph and Hamiltonian (MaxCut)
        self._get_graph()

        # build pennylane Hamiltonian
        # Same convention as _build_maxcut_observable: H = -C
        coeffs = []
        ops = []
        constant = 0.0
        for u, v in self.graph.edges():
            weight = self.graph[u][v].get('weight', 1.0)
            coeffs.append(weight / 2)
            ops.append(qml.PauliZ(wires=u) @ qml.PauliZ(wires=v))
            constant -= weight / 2
        coeffs.append(constant)
        ops.append(qml.Identity(wires=0))
        hamiltonian_pl = qml.Hamiltonian(coeffs, ops)

        # build qaoa ansatz function
        p = self.p

        def qaoa_ansatz(params):
            idx = 0
            for q in range(n_qubits):
                qml.Hadamard(wires=q)
            for layer in range(p):
                gamma = params[idx]; beta = params[idx+1]
                idx += 2
                for u, v in self.graph.edges():
                    qml.CNOT(wires=[u, v])
                    qml.RZ(gamma * self.graph[u][v].get('weight',1.0), wires=v)
                    qml.CNOT(wires=[u, v])
                for q in range(n_qubits):
                    qml.RX(2 * beta, wires=q)

        n_params = 2 * p
        # Same names as the circuit on the myQLM path: γ_0, β_0, γ_1, β_1, ...
        param_names = [f"{angle}_{layer}" for layer in range(p) for angle in ("γ", "β")]
        dev = qml.device('default.qubit', wires=n_qubits)

        @qml.qnode(dev)
        def circuit(params):
            qaoa_ansatz(params)
            return qml.expval(hamiltonian_pl)

        def cost(pvec):
            return float(circuit(pvec))

        # QAOA's cost has a stationary point at all-zero angles (phases don't affect
        # a diagonal observable without a mixer effect), where gradient-based
        # optimizers (Adam, BFGS) cannot move. Start from small random angles unless
        # the caller provides an initial point; np.random is seeded by the engine.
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
        def tracked_cost(pvec):
            value = cost(pvec)
            results.intermediate_energies.append(value)
            return value

        res = minimize(tracked_cost, x0, method=method, options={"maxiter": self.max_iterations})

        results.energy = float(res.fun)
        results.optimal_parameters = dict(zip(param_names, np.asarray(res.x, dtype=float).tolist()))
        results.convergence = bool(res.success)
        results.n_evaluations = len(results.intermediate_energies)
        results.n_qubits = n_qubits
        return results
