"""QGAFF model with a standard parametrized quantum circuit (PQC) and Center Loss."""
import numpy as np
import pennylane as qml
import torch
import torch.nn as nn


class CenterLoss(nn.Module):
    def __init__(self, num_classes, feat_dim):
        super().__init__()
        self.centers = nn.Parameter(torch.randn(num_classes, feat_dim))

    def forward(self, features, labels):
        batch_centers = self.centers[labels]
        diff = features - batch_centers
        return 0.5 * (diff ** 2).sum(dim=1).mean()


class QGAFFModel(nn.Module):
    def __init__(self, in_dim=256, n_qubits=4, embed_dim=32, num_classes=11, n_layers=2):
        super().__init__()
        self.n_qubits = n_qubits
        self.n_layers = n_layers
        self.compress = nn.Linear(in_dim, n_qubits)

        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def _pqc(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.pqc = qml.qnn.TorchLayer(_pqc, {"weights": (n_layers, n_qubits, 3)})
        nn.init.normal_(self.pqc.weights, mean=0.0, std=0.1)

        self.fuse_proj = nn.Sequential(
            nn.Linear(in_dim + n_qubits, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        x = x.float()
        theta = torch.tanh(self.compress(x)) * (np.pi / 2.0)
        q = self.pqc(theta).to(dtype=x.dtype, device=x.device)
        fused = torch.cat([x, q], dim=1)
        embed = self.fuse_proj(fused)
        logits = self.classifier(embed)
        return embed, logits
