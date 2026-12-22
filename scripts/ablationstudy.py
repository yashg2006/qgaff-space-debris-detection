"""Controlled classical-vs-PQC feature fusion and loss/normalization ablation study.

Protocol: Train on Roboflow source features (`roboflow_quantum_fusion`) and evaluate
cross-domain on SPARK features (`spark_balanced`) with fixed class count K = 11 across
seeds [0, 7, 42] under matched dimensions, optimizer, schedule, batch size, and epochs.
"""
import json
import os

import numpy as np
import pennylane as qml
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from sklearn.metrics import accuracy_score, silhouette_score
from sklearn.preprocessing import normalize

from qgaff.qgaff_model import CenterLoss

TRAIN_DATA = "roboflow_quantum_fusion"
TEST_DATA = "spark_balanced"
OUT = "results/controlled_ablation_crossdomain.json"
SEEDS = [0, 7, 42]
NUM_CLASSES = 11
EPOCHS = 60
BATCH = 32
LR = 3e-3
WD = 1e-4
CENTER_LR = 5e-2
CENTER_W = 0.3
EMBED = 32
N_QUBITS = 4
N_LAYERS = 2


class MatchedClassicalBranch(nn.Module):
    """Classical nonlinear 4-d bottleneck matched in parameter count to the 24-param PQC."""

    def __init__(self, n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(n_qubits, n_qubits, bias=True) for _ in range(n_layers))
        self.scales = nn.ParameterList(nn.Parameter(torch.ones(n_qubits)) for _ in range(n_layers))

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        h = theta
        for fc, sc in zip(self.layers, self.scales):
            h = torch.tanh(fc(h)) * sc
        return h


class MatchedQuantumPQCBranch(nn.Module):
    """Standard 4-qubit, 2-layer PennyLane PQC (2 * 4 * 3 = 24 trainable circuit parameters)."""

    def __init__(self, n_qubits: int = N_QUBITS, n_layers: int = N_LAYERS):
        super().__init__()
        dev = qml.device("default.qubit", wires=n_qubits)

        @qml.qnode(dev, interface="torch")
        def _pqc(inputs, weights):
            qml.AngleEmbedding(inputs, wires=range(n_qubits))
            qml.StronglyEntanglingLayers(weights, wires=range(n_qubits))
            return [qml.expval(qml.PauliZ(i)) for i in range(n_qubits)]

        self.pqc = qml.qnn.TorchLayer(_pqc, {"weights": (n_layers, n_qubits, 3)})
        nn.init.normal_(self.pqc.weights, mean=0.0, std=0.1)

    def forward(self, theta: torch.Tensor) -> torch.Tensor:
        return self.pqc(theta)


class ControlledFusionModel(nn.Module):
    """Unified fusion architecture comparing classical vs. 24-parameter PQC branches."""

    def __init__(self, branch_type: str = "quantum", in_dim: int = 256, n_qubits: int = N_QUBITS,
                 n_layers: int = N_LAYERS, embed_dim: int = EMBED, num_classes: int = NUM_CLASSES):
        super().__init__()
        self.compress = nn.Linear(in_dim, n_qubits)
        if branch_type == "quantum":
            self.branch = MatchedQuantumPQCBranch(n_qubits=n_qubits, n_layers=n_layers)
        elif branch_type == "classical":
            self.branch = MatchedClassicalBranch(n_qubits=n_qubits, n_layers=n_layers)
        else:
            raise ValueError(f"Unsupported branch_type: {branch_type}")

        self.fuse_proj = nn.Sequential(
            nn.Linear(in_dim + n_qubits, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x: torch.Tensor):
        x = x.float()
        theta = torch.tanh(self.compress(x)) * (np.pi / 2.0)
        q = self.branch(theta).to(dtype=x.dtype, device=x.device)
        fused = torch.cat([x, q], dim=1)
        embed = self.fuse_proj(fused)
        logits = self.classifier(embed)
        return embed, logits


def train_variant(model: nn.Module, X: np.ndarray, y: np.ndarray, num_classes: int, seed: int,
                  use_center_loss: bool = True, use_l2_norm: bool = True) -> nn.Module:
    torch.manual_seed(seed)
    np.random.seed(seed)

    center = CenterLoss(num_classes=num_classes, feat_dim=EMBED) if use_center_loss else None
    opt_m = optim.Adam(model.parameters(), lr=LR, weight_decay=WD)
    opt_c = optim.Adam(center.parameters(), lr=CENTER_LR) if use_center_loss else None
    sched = optim.lr_scheduler.CosineAnnealingLR(opt_m, T_max=EPOCHS, eta_min=1e-5)

    X_t = torch.tensor(X, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.long)
    model.train()

    for _ in range(EPOCHS):
        perm = torch.randperm(len(X_t))
        for start in range(0, len(X_t), BATCH):
            idx = perm[start:start + BATCH]
            if len(idx) < 2:
                continue
            opt_m.zero_grad()
            if opt_c is not None:
                opt_c.zero_grad()

            emb, logits = model(X_t[idx])
            feat_loss = F.normalize(emb, p=2, dim=1) if use_l2_norm else emb
            loss = F.cross_entropy(logits, y_t[idx])
            if use_center_loss:
                loss = loss + CENTER_W * center(feat_loss, y_t[idx])

            loss.backward()
            opt_m.step()
            if opt_c is not None:
                opt_c.step()
        sched.step()

    return model


def evaluate_variant(model: nn.Module, X: np.ndarray, y: np.ndarray, use_l2_norm: bool = True) -> dict:
    model.eval()
    with torch.no_grad():
        emb, logits = model(torch.tensor(X, dtype=torch.float32))
    emb_np = emb.numpy()
    if use_l2_norm:
        emb_eval = normalize(emb_np, norm="l2")
        sil = float(silhouette_score(emb_eval, y, metric="cosine"))
    else:
        sil = float(silhouette_score(emb_np, y, metric="euclidean"))
    acc = float(accuracy_score(y, logits.argmax(1).numpy()))
    return {"silhouette": sil, "accuracy": acc}


def summarize(runs: list[dict], key: str) -> dict:
    vals = np.array([r[key] for r in runs], dtype=np.float64)
    return {
        "mean": round(float(vals.mean()), 4),
        "std": round(float(vals.std(ddof=1)), 4) if len(vals) > 1 else 0.0,
        "values": [round(float(v), 4) for v in vals],
    }


def main():
    Xtr = np.load(os.path.join(TRAIN_DATA, "features.npy")).astype(np.float32)
    ytr = np.load(os.path.join(TRAIN_DATA, "labels.npy")).astype(np.int64)
    Xte = np.load(os.path.join(TEST_DATA, "features.npy")).astype(np.float32)
    yte = np.load(os.path.join(TEST_DATA, "labels.npy")).astype(np.int64)

    variants = [
        ("Classical_Matched_CE_Center_L2", "classical", True, True),
        ("Quantum_PQC_CE_Center_L2", "quantum", True, True),
        ("Quantum_PQC_CE_Only_L2", "quantum", False, True),
        ("Quantum_PQC_CE_Center_NoL2", "quantum", True, False),
        ("Classical_Matched_CE_Only_L2", "classical", False, True),
        ("Classical_Matched_CE_Center_NoL2", "classical", True, False),
    ]

    results = {
        "config": {
            "evaluation_mode": "cross_domain (train: Roboflow, test: SPARK)",
            "train_data": TRAIN_DATA,
            "test_data": TEST_DATA,
            "n_train": int(len(ytr)),
            "n_test": int(len(yte)),
            "K": NUM_CLASSES,
            "n_qubits": N_QUBITS,
            "n_layers": N_LAYERS,
            "pqc_params": N_LAYERS * N_QUBITS * 3,
            "seeds": SEEDS,
            "epochs": EPOCHS,
            "batch": BATCH,
            "lr": LR,
            "weight_decay": WD,
            "center_lr": CENTER_LR,
            "center_weight": CENTER_W,
            "embed_dim": EMBED,
        },
        "variants": {},
    }

    for name, branch_type, use_center, use_l2 in variants:
        runs = []
        for s in SEEDS:
            torch.manual_seed(s)
            model = ControlledFusionModel(
                branch_type=branch_type,
                in_dim=Xtr.shape[1],
                n_qubits=N_QUBITS,
                n_layers=N_LAYERS,
                embed_dim=EMBED,
                num_classes=NUM_CLASSES,
            )
            model = train_variant(model, Xtr, ytr, NUM_CLASSES, s, use_center_loss=use_center, use_l2_norm=use_l2)
            metrics = evaluate_variant(model, Xte, yte, use_l2_norm=use_l2)
            metrics["seed"] = s
            runs.append(metrics)

        ref_model = ControlledFusionModel(
            branch_type=branch_type,
            in_dim=Xtr.shape[1],
            n_qubits=N_QUBITS,
            n_layers=N_LAYERS,
            embed_dim=EMBED,
            num_classes=NUM_CLASSES,
        )
        total_params = sum(p.numel() for p in ref_model.parameters() if p.requires_grad)
        branch_params = sum(p.numel() for p in ref_model.branch.parameters() if p.requires_grad)

        results["variants"][name] = {
            "branch_type": branch_type,
            "use_center_loss": use_center,
            "use_l2_norm": use_l2,
            "total_params": int(total_params),
            "branch_params": int(branch_params),
            "runs": runs,
            "silhouette": summarize(runs, "silhouette"),
            "accuracy": summarize(runs, "accuracy"),
        }

    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)


if __name__ == "__main__":
    main()
