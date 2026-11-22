"""Public, discoverable list of supported algorithm options.

This module exists mainly for notebooks / quickstarts: users can inspect
available ansatz, optimizers and data encodings without reading source or
reconstructing string lists.
"""

from __future__ import annotations

from typing import Any, Dict

from openvqa.algorithms.vqe import VQE
from openvqa.algorithms.qaoa import QAOA
from openvqa.interop.pennylane_to_qlm import available_templates
from openvqa.quantum_ml import PENNYLANE_EMBEDDINGS, QISKIT_FEATURE_MAPS


AVAILABLE_OPTIONS: Dict[str, Any] = {
    "vqe": {
        "optimizers": list(VQE.SUPPORTED_OPTIMIZERS),
        "ansatz": {
            "internal": list(VQE.SUPPORTED_ANSATZ_INTERNAL),
            "qiskit_templates": list(VQE.SUPPORTED_ANSATZ_QISKIT),
            "pennylane_templates_via_qlm": list(available_templates()),
        },
    },
    "qaoa": {
        "problems": list(QAOA.SUPPORTED_PROBLEMS),
        "optimizers": list(QAOA.SUPPORTED_OPTIMIZERS),
        "ansatz": list(QAOA.SUPPORTED_ANSATZ),
    },
    # Data encodings for quantum machine learning (openvqa.quantum_ml), not for VQE/QAOA
    "quantum_ml": {
        "qiskit_feature_maps": list(QISKIT_FEATURE_MAPS),
        "pennylane_embeddings": list(PENNYLANE_EMBEDDINGS),
    },
}
