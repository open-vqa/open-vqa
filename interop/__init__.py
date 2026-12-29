"""Interoperability with other quantum libraries.

- openvqa.interop.pennylane: pennylane_to_qlm and pennylane_ansatz_to_qlm, which convert
  PennyLane circuits to myQLM, with fixed or trainable angles.
- openvqa.interop.hamiltonians: to_observable, which converts a PennyLane or Qiskit
  Hamiltonian to a myQLM Observable. VQE(hamiltonian=...) uses it.
"""
