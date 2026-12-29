"""Use a Hamiltonian from myQLM, PennyLane or Qiskit."""

import numbers

import pennylane as qml
from qat.core import Observable, Term
from qiskit.quantum_info import SparsePauliOp


def is_hamiltonian(value) -> bool:
    """True for the types that to_observable() takes."""
    return isinstance(value, (Observable, SparsePauliOp, qml.operation.Operator))


def to_observable(hamiltonian, n_qubits: int) -> Observable:
    """The same Hamiltonian as a myQLM Observable on n_qubits qubits.
    
    Takes a myQLM Observable, a PennyLane operator made of Pauli operators, or a Qiskit
    SparsePauliOp. Qubit i of each library becomes qubit i here.
    """
    if isinstance(hamiltonian, Observable):
        terms = [(term.coeff, term.op, term.qbits) for term in hamiltonian.terms]
        terms.append((hamiltonian.constant_coeff, "", []))
    elif isinstance(hamiltonian, SparsePauliOp):
        terms = []
        for label, coeff in hamiltonian.to_list():
            acts = [(pauli, q) for q, pauli in enumerate(reversed(label)) if pauli != "I"]  # Qiskit writes qubit 0 last
            terms.append((coeff, "".join(pauli for pauli, _ in acts), [q for _, q in acts]))
    else:
        sentence = qml.pauli.pauli_sentence(hamiltonian)
        terms = [(coeff, "".join(word.values()), list(word.keys())) for word, coeff in sentence.items()]

    pauli_terms, constant = [], 0.0
    for coeff, paulis, qubits in terms:
        if abs(complex(coeff).imag) > 1e-10:
            raise ValueError(f"A Hamiltonian needs real coefficients; got {coeff} for {paulis} on {list(qubits)}.")
        if any(not isinstance(q, numbers.Integral) or not 0 <= q < n_qubits for q in qubits):
            raise ValueError(f"The Hamiltonian acts on {list(qubits)}, but the qubits are 0 to {n_qubits - 1}. "
                             "Set n_qubits in VQA_myQLM to the size of your Hamiltonian.")
        if paulis:
            pauli_terms.append(Term(complex(coeff).real, paulis, [int(q) for q in qubits]))
        else:
            constant += complex(coeff).real
    return Observable(n_qubits, pauli_terms=pauli_terms, constant_coeff=constant)
