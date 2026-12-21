"""Detector-integrated QGAFF channel-attention refinement for YOLOv8 P3, P4, P5."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .qgaff_model import QGAFFModel

GAP_LAYER = 8
Z_DIM = 32
HIDDEN_DIM = 64


class ZQGAFF(nn.Module):
    """Computes L2-normalized 32-d QGAFF embedding from 256-d layer-8 GAP features
    using the 4-qubit, 2-layer (24-parameter) PennyLane PQC in QGAFFModel.
    """

    def __init__(self, in_dim: int = 256, n_qubits: int = 4, n_layers: int = 2, num_classes: int = 11):
        super().__init__()
        self.qgaff = QGAFFModel(
            in_dim=in_dim,
            n_qubits=n_qubits,
            embed_dim=Z_DIM,
            num_classes=num_classes,
            n_layers=n_layers,
        )
        for p in self.qgaff.classifier.parameters():
            p.requires_grad_(False)

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        embed, _ = self.qgaff(g)
        return F.normalize(embed, p=2, dim=1)


class ZLinear(nn.Module):
    """Classical control branch: z = L2Norm(BN(Linear(256 -> 32)(g)))."""

    def __init__(self, in_dim: int = 256):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Linear(in_dim, Z_DIM),
            nn.BatchNorm1d(Z_DIM),
        )

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.proj(g), p=2, dim=1)


class ScaleAdapter(nn.Module):
    """Scale-specific channel attention: a_s = sigmoid(W2_s * ReLU(W1_s * z + b1_s) + b2_s)."""

    def __init__(self, c_s: int, z_dim: int = Z_DIM, hidden_dim: int = HIDDEN_DIM):
        super().__init__()
        self.fc1 = nn.Linear(z_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, c_s)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, -4.0)

    def forward(self, z: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.fc2(F.relu(self.fc1(z))))


class QGAFFAdapter(nn.Module):
    """Refines detection-head pyramid inputs via F'_s = F_s * (1 + a_s)."""

    def __init__(self, z_kind: str, channels: list[int], gap_dim: int = 256, zero: bool = False):
        super().__init__()
        self.z_kind = z_kind
        self.zero = zero
        self.z = ZQGAFF(in_dim=gap_dim) if z_kind == "qgaff" else ZLinear(in_dim=gap_dim)
        self.scales = nn.ModuleList(ScaleAdapter(c, z_dim=Z_DIM, hidden_dim=HIDDEN_DIM) for c in channels)
        self._gap = None
        self.record = False
        self.stats = [[] for _ in channels]

    def attention(self) -> list[torch.Tensor]:
        if self._gap is None:
            raise RuntimeError("Layer-8 GAP feature was not captured before attention() was called.")
        z = self.z(self._gap)
        return [s(z) for s in self.scales]

    def refine(self, feats: list[torch.Tensor]) -> list[torch.Tensor]:
        if self.zero:
            attn_list = [torch.zeros(f.shape[0], f.shape[1], dtype=f.dtype, device=f.device) for f in feats]
        else:
            attn_list = self.attention()

        if self.record:
            for idx, a_s in enumerate(attn_list):
                self.stats[idx].append(a_s.detach().cpu())

        return [f * (1.0 + a_s[:, :, None, None]) for f, a_s in zip(feats, attn_list)]


def _unwrap_detect_model(model: nn.Module) -> nn.Module:
    return getattr(model, "model", model)


def detect_channels(det_model: nn.Module):
    """Infer channel counts of the detection head inputs and the layer-8 GAP feature."""
    inner = _unwrap_detect_model(det_model)
    seq = getattr(inner, "model", inner)
    head = seq[-1]
    captured = {}

    def _pre_head(_m, args):
        captured["x"] = [t.shape[1] for t in args[0]]

    def _post_gap(_m, _inp, out):
        captured["g"] = out.shape[1]

    h_head = head.register_forward_pre_hook(_pre_head)
    h_gap = seq[GAP_LAYER].register_forward_hook(_post_gap)

    was_training = inner.training
    inner.eval()
    device = next(inner.parameters()).device
    with torch.no_grad():
        inner(torch.zeros(1, 3, 64, 64, device=device))
    inner.train(was_training)

    h_head.remove()
    h_gap.remove()
    return captured["x"], captured["g"]


def attach(det_model: nn.Module, adapter: QGAFFAdapter):
    """Attach layer-8 GAP hook and detection-head pre-hook to the YOLO model."""
    inner = _unwrap_detect_model(det_model)
    seq = getattr(inner, "model", inner)
    head = seq[-1]

    def _gap_hook(_m, _inp, out):
        adapter._gap = out.mean(dim=(2, 3))

    def _detect_pre_hook(_m, args):
        refined = adapter.refine(list(args[0]))
        return (refined,) + tuple(args[1:])

    return [
        seq[GAP_LAYER].register_forward_hook(_gap_hook),
        head.register_forward_pre_hook(_detect_pre_hook),
    ]


def build(det_model: nn.Module, variant: str):
    """Build adapter variant: V1 (linear z), V2 (24-param PQC QGAFF z), or V3 (zeroed refinement)."""
    channels, gap_dim = detect_channels(det_model)
    z_kind = "linear" if variant == "V1" else "qgaff"
    adapter = QGAFFAdapter(z_kind=z_kind, channels=channels, gap_dim=gap_dim, zero=(variant == "V3"))
    return adapter, channels, gap_dim


def n_trainable(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters() if p.requires_grad)
