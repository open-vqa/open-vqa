# OpenVQA: High-Level Quantum Variational Algorithm Framework

A unified, easy-to-use interface for running Variational Quantum Algorithms (VQA) including **VQE** and **QAOA** on multiple quantum backends.

## Features

✅ **Unified API** - Simple, intuitive interface for VQA algorithms  
✅ **Two Backends** - the myQLM simulator (circuits built with Qiskit or PennyLane) and PennyLane's `lightning.qubit`  
✅ **Your Own Problem** - Hamiltonians from myQLM, Qiskit or PennyLane, small molecules, and graphs  
✅ **Your Own Circuit** - from Qiskit or PennyLane  
✅ **Pre-built Components** - Illustrative Hamiltonians, ansatze, and optimizers  
✅ **Automatic Optimization** - Seamless classical optimization, with several random starts if you want  
✅ **Scientific Output** - Result tables that report only what was measured  
✅ **Clear Errors** - Invalid settings raise immediately with a message  

Try them in the [features tutorial](tutorial/features_tutorial.ipynb).

## Installation

**Python version:** use Python 3.10, 3.11 or 3.12 (tested on 3.10 and 3.12).
Python 3.13 and newer do not work yet, because myQLM publishes no builds for them.

**Systems:** Windows, Linux, and macOS on Apple silicon (M1 or newer); myQLM publishes
no builds for Intel Macs. Tested by hand on Windows. The automatic tests run on all three
systems on every push (see the **Actions** tab on GitHub).

```bash
git clone https://github.com/open-vqa/open-vqa.git
cd open-vqa
git checkout alpha1.1   # the branch with the current version; main does not have OpenVQA yet

# Tested versions of every library, plus OpenVQA itself (editable)
python -m pip install -r requirements.txt

# Check: prints the version and the folder it was imported from
python -c "import openvqa; print(openvqa.__version__, openvqa.__file__)"
```

Use the same Python for these commands as for your notebooks (select that
interpreter as the Jupyter kernel). `requirements.txt` pins the exact tested
versions; `python -m pip install -e ".[notebooks]"` installs OpenVQA with the
supported version ranges instead.

For a step-by-step guide (conda or venv) with checks that the installation works,
see [tutorial/setup_environment.ipynb](tutorial/setup_environment.ipynb).

## Quick Start

### Example 1: VQE on the H2-labelled model

```python
from openvqa import VQA_myQLM
from openvqa.algorithms import VQE

# Initialize engine (shots=0: exact expectation values; e.g. shots=1000 adds sampling noise)
engine = VQA_myQLM(n_qubits=2, shots=0, seed=42)

# Create VQE algorithm
algorithm = VQE(
    hamiltonian="H2",
    ansatz="ryrz",
    optimizer="cobyla",
    max_iterations=300,
    n_layers=2
)

# Run optimization
results = engine.run(algorithm)

# Display results
print(results)
print(f"Energy: {results.energy:.10f} (exact minimum: -0.5)")
```

**Output** (from a real run; parameters shortened; `Execution Time` varies, and
`Function Evaluations` can differ a little between runs):
```
======================================================================
VQA OPTIMIZATION RESULTS
======================================================================
Status                       : Completed
Objective Value (energy)     : -0.5000000000
Optimal Parameters           : {'theta_q0_L0_RY': 1.5707953973406406, 'theta_q0_L0_RZ': 2.2056951336360924, ...}
Number of Qubits             : 2
Circuit Depth                : 9
Optimizer                    : cobyla
Function Evaluations         : 197
Shots                        : 0 (exact expectation)
Execution Time (s)           : 2.28
Backend Used                 : myQLM qat.clinalg.qpu.CLinalg
======================================================================
Energy: -0.5000000000 (exact minimum: -0.5)
```

"H2" here is a small illustrative model, not the hydrogen molecule; see
[Supported Hamiltonians](#supported-hamiltonians). With `shots > 0` the energy is
a sampled estimate, measured ten more times at the final angles: `results.energy` is the
average and `results.energy_error` its uncertainty, shown after `+/-` in the table.
It changes between runs and can even fall slightly below the exact minimum.

The table is plain text, so it prints everywhere, also into a log file on Windows. It
spells θ as `theta`; the names in `results.optimal_parameters` keep the θ.

### Example 2: QAOA for MaxCut

```python
import networkx as nx
from openvqa import VQA_myQLM
from openvqa.algorithms import QAOA

# The graph to split into two groups: four nodes in a ring
graph = nx.cycle_graph(4)

# Initialize engine
engine = VQA_myQLM(n_qubits=4, shots=0, seed=42)

# Create QAOA algorithm
algorithm = QAOA(
    graph=graph,
    optimizer="cobyla",
    max_iterations=300,
    p=2
)

# Run optimization
results = engine.run(algorithm)

# Display results
print(results)
print(f"Expected cut value: {-results.energy:.4f}")  # energy = -cut; the maximum is 4
print("Best split:", results.best_split)              # the group (0 or 1) of each node
```

## Architecture

### Core Components

```
openvqa/
├── __init__.py           # Package exports
├── engine.py             # VQA_myQLM engine and VQAResults
├── options.py            # AVAILABLE_OPTIONS (supported names)
├── algorithms/
│   ├── __init__.py
│   ├── vqe.py            # VQE algorithm
│   ├── qaoa.py           # QAOA algorithm
│   └── pennylane_run.py  # The PennyLane run that VQE and QAOA share
├── interop/
│   ├── pennylane.py         # pennylane_to_qlm, pennylane_ansatz_to_qlm: PennyLane circuits -> myQLM
│   └── hamiltonians.py      # to_observable: PennyLane and Qiskit Hamiltonians -> myQLM
├── mathematical_tools/   # Adam optimizer
├── examples/             # Demo notebooks (one settings cell)
└── tutorial/             # Tutorial notebooks
```

### Class Hierarchy

#### VQA_myQLM (Engine)
Main execution engine for managing quantum simulations and optimization.

**Parameters:**
- `n_qubits` (int): Number of qubits (2 for H2, 4 for LiH)
- `backend` (str): `"qat.simulators.qubit"` (default, myQLM simulator) or `"pennylane"` (PennyLane `lightning.qubit`); any other name raises
- `shots` (int): Measurement shots; `0` (the default) gives exact expectation values; e.g. `1000` adds the sampling noise of real hardware. Applied on the myQLM path only:
  the PennyLane path (`backend="pennylane"` or `optimizer="adam"`) computes exact values
  and prints a warning when `shots > 0`
- `seed` (int): Seeds NumPy, which makes `shots=0` runs reproducible (sampling with `shots > 0` is not seeded)
- `verbose` (bool): Enable verbose output
- `raise_on_error` (bool): Re-raise errors from `run()` (default: True); if False, a failed `VQAResults` with `error` set is returned

**Methods:**
- `run(algorithm)` → VQAResults
- `create_optimizer(name, max_iterations)` → Optimizer plugin

#### VQE (Algorithm)
Variational Quantum Eigensolver for ground state energy computation.

**Parameters:**
- `hamiltonian`: "ising" (any number of qubits), the illustrative models "H2" (2 qubits) and "LiH" (4 qubits), or your own from myQLM, PennyLane or Qiskit (see [Custom Hamiltonian](#custom-hamiltonian))
- `field` (float): Strength of the field in the "ising" model, any real number (default 1.0)
- `ansatz` (str): "ryrz", "linear", "ry_chain", a Qiskit circuit ("RealAmplitudes", "EfficientSU2", "TwoLocal") or a PennyLane template name ("StronglyEntanglingLayers", "BasicEntanglerLayers", "RandomLayers"), or your own PennyLane function (see [Your Own PennyLane Circuit](#your-own-pennylane-circuit))
- `weights_shape` (tuple): Shape of the weights your own PennyLane function takes
- `optimizer` (str): "cobyla", "nelder-mead", "bfgs", "spsa" or "adam"
- `max_iterations` (int): Maximum optimizer iterations (default: 1000, or 100 for Adam and
  SPSA, which always run every iteration)
- `n_starts` (int): Number of random starting points to try (default: 1); the lowest energy
  is kept. See [Several Random Starts](#several-random-starts)
- `n_layers` (int): Number of ansatz layers
- `optimizer_options` (dict): e.g. `{"learning_rate": 0.05}` for Adam

**Methods:**
- `build_ansatz(n_qubits)` → (QuantumCircuit, params)
- `build_hamiltonian(n_qubits)` → Observable
- `exact_energy(n_qubits)` → the exact lowest energy, computed classically (up to 14 qubits)
- `execute(engine, qpu)` → VQAResults

#### QAOA (Algorithm)
Quantum Approximate Optimization Algorithm for combinatorial problems.

**Parameters:**
- `problem` (str): "maxcut" (currently the only problem)
- `graph` (networkx graph): The graph to split, with nodes 0, 1, 2, ... and an optional `weight`
  on each edge (default: a random weighted graph where every pair is connected)
- `graph_size` (int): Number of nodes (= qubits) of the random graph (default: 4). The engine
  must use the same `n_qubits`
- `optimizer` (str): "cobyla", "nelder-mead", "bfgs", "spsa" or "adam"
- `max_iterations` (int): Maximum optimizer iterations (default: 1000, or 100 for Adam and
  SPSA, which always run every iteration)
- `n_starts` (int): Number of random starting points to try (default: 1); the lowest energy
  is kept. See [Several Random Starts](#several-random-starts)
- `p` (int): QAOA depth: the number of layers, each a problem layer built from the graph
  and a mixer layer

```python
import networkx as nx

graph = nx.cycle_graph(5)
results = VQA_myQLM(n_qubits=5, backend="pennylane", seed=1).run(QAOA(graph=graph, p=2))
print(results.best_split, results.best_cut)   # the group (0 or 1) of each node, and the cut
```

`results.energy` is minus the expected (average) cut. `results.best_split` is the best split
among 1000 measurements of the final circuit. On a small graph random guesses find it too, so
judge QAOA by its expected cut. Join repeated edges into one: a `nx.MultiGraph` is refused.

QAOA always runs its own circuit, built from the graph. To try a general-purpose circuit
such as `RealAmplitudes` on a MaxCut problem, use
`VQE(hamiltonian=QAOA(graph=graph).build_observable(), ansatz="RealAmplitudes")`.

**Methods:**
- `build_circuit()` → (QuantumCircuit, params)
- `build_observable()` → Observable
- `execute(engine, qpu)` → VQAResults

To solve another problem, see [Your Own QAOA Problem](#your-own-qaoa-problem).

#### VQAResults (Container)
Stores and formats optimization results.

**Attributes:**
- `energy` (float): Final objective value (VQE energy; for QAOA, minus the expected cut).
  With `shots > 0`, the average of ten new measurements at the final angles
- `energy_error` (float or None): Standard error of `energy`: the true energy of the final
  angles is usually within two of them. 0 for exact expectation values
- `optimal_parameters` (dict): Optimized angle of each parameter, by name, on every backend
  (for `ryrz`: `θ_q{qubit}_L{layer}_{gate}`, e.g. `θ_q0_L1_RZ`)
- `n_qubits` (int): Number of qubits used
- `circuit_depth` (int or None): Depth of the circuit actually executed (None where not measured)
- `n_evaluations` (int or None): Objective evaluations performed
- `intermediate_energies` (list): Objective value of every evaluation. The gradients of Adam
  and BFGS on PennyLane are computed separately and not counted
- `start_energies` (list): Energy reached from each random start; all the other results
  except `wall_time` belong to the best one
- `best_split` (list) and `best_cut` (float): MaxCut only: the group (0 or 1) of each node in the
  best split measured, and its cut
- `convergence` (bool or None): The optimizer's own success flag (None for Adam, which runs a fixed number of steps).
  It is not in the table: `True` means that the optimizer stopped by itself, not that the energy is right
- `shots` (int): Shots used (0 = exact expectation values)
- `wall_time` (float): Execution time in seconds
- `backend` (str): Simulator that executed the job
- `optimizer_name` (str): Optimizer name
- `success` (bool): Whether the run completed
- `error` (str or None): Error message when `raise_on_error=False` and the run failed

## Supported Hamiltonians

| Hamiltonian | Qubits | Definition | Exact minimum |
|-------------|--------|------------|---------------|
| **H2** | 2 | 0.5 I + 0.5 Z0 + 0.5 Z1 + 0.25 X0X1 + 0.25 Y0Y1 | -0.5 |
| **LiH** | 4 | 10 Pauli terms plus a constant (-0.198) | -1.983153 |
| **ising** | 2 or more | -(Z0Z1 + Z1Z2 + ...) - `field` (X0 + X1 + ...) | `exact_energy(n_qubits)` |

**Ising chain:** a row of spins. Neighbours want to point the same way, and `field`, any
real number, pushes each spin sideways. Unlike H2 and LiH, its lowest state is entangled,
so longer chains are a real test: VQE often stops above the exact energy.

```python
vqe = VQE(hamiltonian="ising", field=0.37, max_iterations=500)
result = VQA_myQLM(n_qubits=4, seed=42).run(vqe)
print(result.energy, "exact:", vqe.exact_energy(4))
```

H2 and LiH are small illustrative models named after molecules, not molecular
Hamiltonians: there is no geometry, basis set or qubit mapping behind them, so
their energies are in model units, not Hartree. Compare VQE results with the
exact minimum above. LiH is harder: VQE often stops above its minimum, in a local
minimum.

For a real molecule, see [Real Molecules](#real-molecules); for any other problem, see
[Custom Hamiltonian](#custom-hamiltonian).

## Supported Ansatze

| Ansatz | Description | Parameters | Notes |
|--------|-------------|-----------|-------|
| **ryrz** | Hadamards, then per layer RY and RZ on every qubit and a CNOT ring | 2LN | Default |
| **linear** | Per layer RX on every qubit and a CNOT chain | LN | Shallow circuits |
| **ry_chain** | X on the first N/2 qubits, then RY + CNOT per qubit | N | Illustrative only; it does not reach the H2-model minimum. Formerly named `uccsd`, but it is not a UCCSD ansatz |
| **RealAmplitudes**, **EfficientSU2**, **TwoLocal** | Qiskit circuit library (`TwoLocal` uses RY + CX) | see Qiskit | myQLM path only |
| **StronglyEntanglingLayers**, **BasicEntanglerLayers**, **RandomLayers** | PennyLane templates | 3LN, LN, 3LN | The real PennyLane circuits, on both backends |
| **your own PennyLane function** | Any PennyLane gates and templates | `weights_shape` | Runs on both backends; see below |

*Parameters:* L = layers, N = qubits. With `optimizer="adam"` or `backend="pennylane"`,
only `ryrz` and PennyLane circuits are available.

## Supported Optimizers

| Optimizer | Runs on | Features |
|-----------|---------|----------|
| **COBYLA** | SciPy, via myQLM's `ScipyMinimizePlugin` | Gradient-free and robust; copes with `shots > 0` |
| **Nelder-Mead** | SciPy, via myQLM | Simplex-based; needs many iterations and struggles with `shots > 0` |
| **BFGS** | SciPy, via myQLM | Quasi-Newton; fast with `shots=0`, stalls on sampling noise. Numerical gradients on myQLM, exact ones (much faster) with `backend="pennylane"` |
| **SPSA** | myQLM's `SPSAMinimizePlugin` | Made for `shots > 0`: compares two energies per iteration, whatever the number of angles. Needs many iterations (try 150 or more); myQLM backend only |
| **Adam** | OpenVQA `AdamOptimizer` on PennyLane `lightning.qubit` | Exact gradients, fixed number of steps; `ryrz` and PennyLane circuits only. With the myQLM backend it still runs on PennyLane, and prints a warning |

**Which one to use:** start with COBYLA. With `shots=0`, BFGS is often faster. With
`shots > 0`, use SPSA or COBYLA: BFGS and Nelder-Mead get lost in the sampling noise.

**`optimizer_options`** (a dict) works on the PennyLane path only (`backend="pennylane"`
or `optimizer="adam"`). Unknown names are refused, and options that a run does not
use give a warning.

| Option | Default | Meaning |
|--------|---------|---------|
| `learning_rate` | 0.01 | Adam's step size: lower it if the energy jumps around, raise it if the energy moves too slowly |
| `beta1`, `beta2`, `epsilon` | 0.9, 0.999, 1e-8 | Adam's averaging and stability constants |
| `finite_diff_eps` | 1e-6 | Step of Adam's finite-difference gradients. They are used only if your own circuit does not allow exact ones, for example with `float(w[0])` or `math.sin(w[0])` |
| `initial_point` | random | Starting angles, one per parameter; not together with `n_starts` above 1 |
| `init_scale` | 0.1 | Spread of the random starting angles |

## Running PennyLane and Qiskit Circuits on myQLM

Write a circuit with the library's own templates, with any layers, repetitions
or options, and convert it to a myQLM circuit.

**PennyLane** (embeddings, layers, any template), with `pennylane_to_qlm`:

```python
import numpy as np
import pennylane as qml
from openvqa.interop.pennylane import pennylane_to_qlm

def circuit(x, weights):
    qml.AngleEmbedding(x, wires=[0, 1])
    qml.StronglyEntanglingLayers(weights, wires=[0, 1])

x = np.array([0.4, 0.9])
weights = np.random.uniform(0, 2 * np.pi, size=(2, 2, 3))
qlm_circuit = pennylane_to_qlm(circuit, x, weights, wires=[0, 1])
```

**Qiskit** (feature maps, circuit library), with myQLM's own converter. Decompose
the circuit fully first: a partial decomposition leaves gates that
`qiskit_to_qlm` converts incorrectly.

```python
from qiskit.circuit.library import ZZFeatureMap
from qat.interop.qiskit import qiskit_to_qlm

feature_map = ZZFeatureMap(2, reps=2).assign_parameters([0.4, 0.9])
qlm_circuit = qiskit_to_qlm(feature_map.decompose(reps=10))
```

Both give a myQLM circuit that runs on any myQLM QPU, for example
`get_default_qpu().submit(qlm_circuit.to_job())`. The angles are fixed numbers
(the data and weights you pass in). To keep the weights trainable on myQLM, use
`pennylane_ansatz_to_qlm(qfunc, weights_shape, wires)`; VQE does this for you (below).

## Advanced Usage

### Custom Hamiltonian

Pass your own Hamiltonian to VQE. It can be a myQLM `Observable`, a PennyLane Hamiltonian or
a Qiskit `SparsePauliOp`, and runs on both backends:

```python
from qat.core import Observable, Term

hamiltonian = Observable(2, pauli_terms=[
    Term(0.25, "Z", [0]),
    Term(0.25, "XX", [0, 1]),
], constant_coeff=0.5)

vqe = VQE(hamiltonian=hamiltonian)
results = VQA_myQLM(n_qubits=2, seed=42).run(vqe)
print(results.energy, "exact:", vqe.exact_energy(2))
```

If it depends on the number of qubits, write `build_hamiltonian(self, n_qubits)` in a class
based on `VQE` instead.

VQE finds the lowest energy, the ground state. For the first excited state, run it twice with a
penalty on the ground state: see step 7 of the [features tutorial](tutorial/features_tutorial.ipynb).

### Real Molecules

PennyLane builds the Hamiltonian of a small molecule from its atoms and their positions. Here
is hydrogen, H2, with 4 qubits. Energies are in Hartree:

```python
import numpy as np
import pennylane as qml

molecule = qml.qchem.Molecule(["H", "H"], np.array([[0, 0, 0], [0, 0, 0.74]]), unit="angstrom")
hamiltonian, n_qubits = qml.qchem.molecular_hamiltonian(molecule)

n_electrons = 2
start = qml.qchem.hf_state(n_electrons, n_qubits)
singles, doubles = qml.qchem.excitations(n_electrons, n_qubits)

def circuit(w):  # moves one or two electrons at a time
    qml.AllSinglesDoubles(w, wires=range(n_qubits), hf_state=start, singles=singles, doubles=doubles)

vqe = VQE(hamiltonian=hamiltonian, ansatz=circuit, optimizer="bfgs",
          weights_shape=(len(singles) + len(doubles),))
results = VQA_myQLM(n_qubits=n_qubits, backend="pennylane", seed=1).run(vqe)
print(results.energy)   # -1.137284, the exact energy in this basis (STO-3G)
```

- **Other molecules:** change the atoms, positions and `n_electrons`. LiH needs 12 qubits, water 14.
- **Fewer qubits:** `molecular_hamiltonian(molecule, active_electrons=2, active_orbitals=3)` keeps
  only the most important electrons (then `n_electrons = 2`). LiH then needs 6 qubits. Water,
  BeH2, NH3 and N2 with 4 active electrons in 4 orbitals need 8, and VQE matches the exact energy
  of that simplified model.
- **Limits:** without extra packages, PennyLane covers the elements from H to Ne and an even
  number of electrons.
- `exact_energy()` looks at every number of electrons, so for an ion such as HeH+ it can give
  the energy of another charge.

### Custom Ansatz

Return your own Qiskit circuit and its parameters from `build_ansatz()`:

```python
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

class MyAnsatzVQE(VQE):
    def build_ansatz(self, n_qubits):
        circuit = QuantumCircuit(n_qubits)
        params = [Parameter(f"θ_{q}") for q in range(n_qubits)]
        for q in range(n_qubits):
            circuit.ry(params[q], q)
        for q in range(n_qubits - 1):
            circuit.cx(q, q + 1)
        return circuit, params

results = VQA_myQLM(n_qubits=2).run(MyAnsatzVQE(hamiltonian="H2"))
```

This runs on the myQLM backend. `backend="pennylane"` and `optimizer="adam"` build
their circuit in PennyLane, so they refuse a custom `build_ansatz()` rather than ignore it.

### Your Own PennyLane Circuit

Write the ansatz as a PennyLane function of the weights, with any gates or templates, and
give its `weights_shape`. myQLM's optimizer tunes the weights as variables, and
`backend="pennylane"` runs the very same circuit:

```python
import pennylane as qml

def my_circuit(weights):
    qml.StronglyEntanglingLayers(weights, wires=range(4))

vqe = VQE(hamiltonian="ising", ansatz=my_circuit, weights_shape=(2, 4, 3), max_iterations=1000)
result = VQA_myQLM(n_qubits=4).run(vqe)    # result.optimal_parameters: θ_0, θ_1, ...
```

A template that takes several arrays still gets one `weights` array: slice it inside your
function. The [PennyLane tutorial](tutorial/pennylane_tutorial.ipynb) also shows
`pennylane_ansatz_to_qlm` on its own, and compares three circuits.

### Your Own QAOA Problem

Give the energy to minimise and the circuit in a class based on `QAOA`. Here the lowest
energy, -3, has all three qubits in state 1:

```python
from qat.core import Observable, Term
from qiskit import QuantumCircuit
from qiskit.circuit import Parameter

class OnesProblem(QAOA):
    def build_observable(self):
        return Observable(3, pauli_terms=[Term(1.0, "Z", [q]) for q in range(3)])

    def build_circuit(self):
        gamma, beta = Parameter("γ_0"), Parameter("β_0")
        circuit = QuantumCircuit(3)
        for q in range(3):
            circuit.h(q)
            circuit.rz(2 * gamma, q)  # the problem
            circuit.rx(2 * beta, q)   # the mixer
        return circuit, [gamma, beta]

results = VQA_myQLM(n_qubits=3, seed=1).run(OnesProblem(graph_size=3, max_iterations=300))
```

This runs on the myQLM backend. `backend="pennylane"` and `optimizer="adam"` refuse it,
because they build MaxCut themselves.

### Several Random Starts

An optimizer can get stuck far above the lowest energy. Try several starting points and keep
the best:

```python
vqe = VQE(hamiltonian="LiH", n_starts=3)
result = VQA_myQLM(n_qubits=4, seed=1).run(vqe)
print(result.start_energies)   # the energy from each start; result.energy is the lowest
```

The first start is the same as without `n_starts`; the others use random angles from the full
circle. Each start takes as long as one run.

### Multiple Optimizers Comparison

```python
optimizers = ["cobyla", "nelder-mead", "bfgs"]
results_dict = {}

for opt in optimizers:
    engine = VQA_myQLM(n_qubits=2, shots=0, seed=42)
    algorithm = VQE(hamiltonian="H2", optimizer=opt, max_iterations=100)
    results = engine.run(algorithm)
    results_dict[opt] = results.energy

# Compare energies
for opt, energy in results_dict.items():
    print(f"{opt:15s}: {energy:.10f}")
```

## Performance

No benchmark suite is published yet. The examples above take a few seconds on
a laptop; exact simulation cost grows exponentially with the number of qubits.
Every result reports its own `wall_time`, `n_evaluations` and `circuit_depth`.

For exact energies (`shots=0`), `backend="pennylane"` with `optimizer="bfgs"` is usually the
fastest choice.

## Troubleshooting

### Installation fails on Python 3.13 or newer

**Error:** `No matching distribution found for qat-core` or
`requires a different Python`

**Solution:** myQLM has no builds for Python 3.13+ yet. Install Python 3.12
(or 3.10/3.11), create a fresh environment with it, and install again.

### Import Errors

**Error:** `ModuleNotFoundError: No module named 'openvqa'`

**Solution:** Install the package from the repository root with the same Python
your notebook kernel uses: `python -m pip install -e .`

**Error:** `ImportError: No module named 'qat'`

**Solution:** Install myQLM
```bash
python -m pip install -r requirements.txt
```

### Backend Not Found

**Error:** `Backend qat.simulators.qubit not found`

**Solution:** Ensure QLM is properly installed
```bash
python -c "from qat.qpus import get_default_qpu; print(get_default_qpu())"
```

### Optimization Not Converging

**Solution:** Try these steps:
1. Plot `results.intermediate_energies`: if the energy is still falling at the end, increase
   `max_iterations`
2. If it is flat but too high, try several random starts with `n_starts`, or a larger circuit
   with `n_layers`
3. Keep `shots=0` (the default) while developing: sampling noise can stall BFGS and Nelder-Mead
4. Change `optimizer` (try COBYLA first)
5. If there are too many angles to tune, reduce `n_layers`
6. For Adam, change `learning_rate` (see [Supported Optimizers](#supported-optimizers))

## API Reference

See docstrings in source files:
- `openvqa.engine.VQA_myQLM`
- `openvqa.algorithms.vqe.VQE`
- `openvqa.algorithms.qaoa.QAOA`
- `openvqa.engine.VQAResults`

## Examples

To see what OpenVQA can do, open the [features tutorial](tutorial/features_tutorial.ipynb). It
shows how myQLM, Qiskit and PennyLane work together, with examples to change. All the tutorials
are listed in [tutorial/README.md](tutorial/README.md).

Run the demo notebooks:

```bash
jupyter notebook examples/vqe_demo.ipynb
jupyter notebook examples/qaoa_demo.ipynb
```

## Contributing

To extend OpenVQA:

1. **Add new Hamiltonian**: Pass it to `VQE(hamiltonian=...)`, or extend `VQE.build_hamiltonian()`
2. **Add new Ansatz**: Extend `VQE.build_ansatz()`
3. **Add new Algorithm**: Create new class inheriting from algorithm template
4. **Add new Backend**: Extend `VQA_myQLM` with backend support

Before opening a pull request, run the tests; see [CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@software{openvqa2025,
  title={OpenVQA: High-Level Quantum Variational Algorithm Framework},
  author={OpenVQA Contributors},
  year={2025},
  url={https://github.com/open-vqa/open-vqa}
}
```

## References

- [Variational Quantum Eigensolver (VQE)](https://arxiv.org/abs/1509.04279)
- [Quantum Approximate Optimization (QAOA)](https://arxiv.org/abs/1411.4028)
- [QLM Documentation](https://myqlm.github.io/)
- [Qiskit 0.46 documentation](https://quantum.cloud.ibm.com/docs/en/api/qiskit/0.46), the version OpenVQA uses
- Optimizers: COBYLA (Powell, 1994), Nelder-Mead (Nelder & Mead, 1965), BFGS (Broyden,
  Fletcher, Goldfarb and Shanno, 1970), SPSA (Spall, 1992), [Adam (Kingma & Ba, 2014)](https://arxiv.org/abs/1412.6980)

## License

MIT License - See LICENSE.md

---

**Status:** Alpha: APIs and results may still change
