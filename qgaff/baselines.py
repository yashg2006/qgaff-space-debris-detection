"""Classical baseline used by scripts/eval_separability.py.

SimpleMLP copied unchanged from revision_experiments/experiment_1_classical_baselines.py (class and its imports only).
"""
import torch.nn as nn


class SimpleMLP(nn.Module):
    """256 → 128 → 32 → embed_dim, then classifier head."""
    def __init__(self, in_dim=256, embed_dim=32, num_classes=11):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(in_dim, 128),
            nn.BatchNorm1d(128),
            nn.GELU(),
            nn.Dropout(0.15),
            nn.Linear(128, 64),
            nn.BatchNorm1d(64),
            nn.GELU(),
            nn.Dropout(0.10),
            nn.Linear(64, embed_dim),
            nn.BatchNorm1d(embed_dim),
        )
        self.classifier = nn.Linear(embed_dim, num_classes)

    def forward(self, x):
        embed = self.encoder(x)
        logits = self.classifier(embed)
        return embed, logits
