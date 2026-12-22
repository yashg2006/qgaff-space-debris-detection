"""QGAFF representation and fusion module with a 4-qubit PennyLane PQC and Center Loss."""
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class CenterLoss(nn.Module):
    """Intra-class feature compactness loss in the embedding space."""

    def __init__(self, num_classes: int, feat_dim: int):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
        batch_centers = self.centers[labels]
        diff = features - batch_centers
        return 0.5 * (diff ** 2).sum(dim=1).mean()


def _build_pqc_layer(n_qubits: int = 4, n_layers: int = 2) -> qml.qnn.TorchLayer:
    """Build a differentiable PennyLane QNode wrapped as a PyTorch TorchLayer.

    Parameter tensor shape: (n_layers, n_qubits, 3) -> 2 * 4 * 3 = 24 parameters.
    """
    dev = qml.device("default.qubit", wires=n_qubits)

    @qml.qnode(dev, interface="torch")
    def _circuit(inputs, weights):
        qml.AngleEmbedding(inputs, wires=range(n_qubits))
        qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
        return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

    return qml.qnn.TorchLayer(_circuit, {"weights": (n_layers, n_qubits, 3)})


class QGAFFModel(nn.Module):
    """Compresses 256-d GAP features to 4 angles, evaluates the 24-param PQC,
    concatenates [g || q] (260-d), and projects to a 32-d embedding with BatchNorm.
    """

    def __init__(self, in_dim: int = 256, n_qubits: int = 4, embed_dim: int = 32,
                 num_classes: int = 11, n_layers: int = 2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.compress = nn.Linear(in_dim, n_qubits)
        self.pqc = _build_pqc_layer(n_qubits=n_qubits, n_layers=n_layers)
        nn.init.normal_(self.pqc.weights, mean=0.0, std=0.1)

        self.fuse_proj = nn.Sequential(
            nn.Linear(in_dim + n_qubits, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor):
        x = x.float()
        angles = torch.tanh(self.compress(x)) * (np.pi / 2.0)
        q = self.pqc(angles).to(dtype=x.dtype, device=x.device)
        fused = torch.cat([x, q], dim=1)
        embed = self.fuse_proj(fused)
        logits = self.classifier(embed)
        return embed, logits
