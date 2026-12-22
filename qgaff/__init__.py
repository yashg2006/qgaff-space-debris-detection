"""QGAFF: feature fusion module and detector channel-attention adapter (code release v1.0.1).

The PennyLane circuit (qgaff.quantum_circuit) is imported lazily so that the classical model and the adapter
can be used without loading PennyLane.
"""
from .qgaff_model import QGAFFModel, CenterLoss
from .baselines import SimpleMLP
from .adapter import QGAFFAdapter, ScaleAdapter, ZQGAFF, ZLinear, attach, build, detect_channels, n_trainable

__all__ = ["QGAFFModel", "CenterLoss", "SimpleMLP", "QGAFFAdapter", "ScaleAdapter", "ZQGAFF", "ZLinear",
           "attach", "build", "detect_channels", "n_trainable", "QuantumFusionModel"]


def __getattr__(name):
    if name == "QuantumFusionModel":      # the circuit function itself: qgaff.quantum_circuit.quantum_circuit
        from .quantum_circuit import QuantumFusionModel
        return QuantumFusionModel
    raise AttributeError(f"module 'qgaff' has no attribute {name!r}")
