"""Data encodings for quantum machine learning (kernels, QNNs, classifiers).

VQE and QAOA do not use these: they have no input data to encode.
"""

from openvqa.quantum_ml.encodings import PENNYLANE_EMBEDDINGS, QISKIT_FEATURE_MAPS, embed, encode, feature_map

__all__ = ["feature_map", "encode", "embed", "QISKIT_FEATURE_MAPS", "PENNYLANE_EMBEDDINGS"]
