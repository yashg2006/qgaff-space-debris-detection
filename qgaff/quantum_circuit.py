import pennylane as qml
import torch
import torch.nn as nn

n_qubits = 4
dev = qml.device("default.qubit", wires=n_qubits)


@qml.qnode(dev, interface="torch")
def quantum_circuit(inputs, weights):
    # AngleEmbedding to encode 4 features into 4 qubits
    qml.AngleEmbedding(inputs, wires=range(n_qubits))
    # StronglyEntanglingLayers for parametrized quantum circuit
    qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
    # Return expectation values (4-dim vector)
    return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]


class QuantumFusionModel(nn.Module):
    def __init__(self, num_classes):
        super().__init__()
        # 1. Linear compression (256 -> 4)
        self.compress = nn.Linear(256, n_qubits)

        # 2. PennyLane TorchLayer
        weight_shapes = {"weights": (2, n_qubits, 3)}  # 2 layers
        self.q_layer = qml.qnn.TorchLayer(quantum_circuit, weight_shapes)

        # 3. Final Classifier (4 -> num_classes)
        self.classifier = nn.Linear(n_qubits, num_classes)

    def forward(self, x, return_features=False):
        x = x.float()
        x = self.compress(x)
        x = torch.tanh(x) * (torch.pi / 2.0)
        q_out = self.q_layer(x).to(dtype=x.dtype, device=x.device)
        logits = self.classifier(q_out)

        if return_features:
            return logits, q_out
        return logits
