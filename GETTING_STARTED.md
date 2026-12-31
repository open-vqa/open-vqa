# Getting Started with OpenVQA

Your first runs, in a few minutes. The [README](README.md) is the full reference, and the
[tutorials](tutorial/README.md) teach VQE and QAOA step by step, and the
[features tutorial](tutorial/features_tutorial.ipynb) shows everything OpenVQA can do.

## 1. Install

Follow [Installation](README.md#installation), or the step-by-step
[setup notebook](tutorial/setup_environment.ipynb), which also checks that everything works.

## 2. The three pieces of every run

- an **engine**, where and how the circuits run: `VQA_myQLM`;
- an **algorithm**, what to solve: `VQE` or `QAOA`;
- the **results** that the engine returns.

```python
from openvqa import VQA_myQLM, VQE

engine = VQA_myQLM(n_qubits=2, shots=0, seed=42)   # myQLM simulator; shots=0: exact energies
vqe = VQE(hamiltonian="H2", ansatz="ryrz", optimizer="cobyla", max_iterations=300)

results = engine.run(vqe)
print(results)          # a table of what ran and what it found
print(results.energy)   # -0.5, the exact lowest energy of this model
```

QAOA works the same way. Its energy is minus the expected cut:

```python
from openvqa import VQA_myQLM, QAOA

results = VQA_myQLM(n_qubits=4, seed=42).run(QAOA(graph_size=4, p=2, max_iterations=300))
print("Expected cut:", -results.energy)   # on a random weighted graph with 4 nodes
```

Each line of the results table is explained under [VQAResults](README.md#vqaresults-container).

## 3. Change one thing at a time

- **Circuit and optimizer:** `ansatz=`, `n_layers=` and `optimizer=`; the choices are in
  [Supported Ansatze](README.md#supported-ansatze) and
  [Supported Optimizers](README.md#supported-optimizers).
- **Measurement noise:** `VQA_myQLM(..., shots=1000)` estimates each energy from samples,
  like real hardware. `results.energy_error` says how uncertain the final energy is.
- **Another simulator:** `VQA_myQLM(..., backend="pennylane")` runs on PennyLane.
- **Your own problem or circuit:** [Custom Hamiltonian](README.md#custom-hamiltonian),
  [Real Molecules](README.md#real-molecules) and [Custom Ansatz](README.md#custom-ansatz).
- **Your own graph:** `QAOA(graph=my_graph)`; `results.best_split` is the best split it measured.
- **PennyLane or Qiskit circuits on myQLM:**
  [Running PennyLane and Qiskit Circuits on myQLM](README.md#running-pennylane-and-qiskit-circuits-on-myqlm).

If something goes wrong, see [Troubleshooting](README.md#troubleshooting).
