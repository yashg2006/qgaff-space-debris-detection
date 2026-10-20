"""QGAFF-guided channel refinement of the YOLOv8 Detect inputs (manuscript Section 3.6.1, Eqs. 15-17).

  z_i  = 32-d embedding of the layer-8 GAP feature (256-d) of image i
  Eq.15  a_s = sigmoid(W2_s · ReLU(W1_s · z_i + b1_s) + b2_s),  W1_s: 32 -> 64, W2_s: 64 -> C_s   (one per scale s)
  Eq.16  F'_s = F_s ⊙ (1 + a_s)          (a_s reshaped to C_s x 1 x 1)
  Eq.17  y_hat = H({F'_s})              (unchanged, frozen Detect head)

Variants
  V0  no adapter (baseline best.pt)
  V3  adapter attached, a_s forced to 0 (must reproduce V0 exactly)
  V1  control: z = L2norm(BN(Linear(256 -> 32)(f_GAP)))                (no QGAFF)
  V2  method:  z = L2norm(QGAFF embedding of f_GAP)  using QGAFFModel from
      qgaff/qgaff_model.py (classical cos/sin surrogate of the 4-qubit circuit,
      fusion Linear(260 -> 32) + BN). QGAFF's classifier head is not used (trained only through the detection loss).

Wiring: a forward hook on model.model[8] stores the GAP feature; a forward_pre_hook on the Detect layer replaces
[P3, P4, P5] by [F'3, F'4, F'5]. The detector (backbone, neck, head) stays frozen.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

from .qgaff_model import QGAFFModel

GAP_LAYER = 8
Z_DIM, HIDDEN = 32, 64


class ZQGAFF(nn.Module):
    """V2: z = L2-normalised QGAFF embedding, computed by the existing QGAFFModel.forward.
    Its classifier head gets no gradient here (no classification loss), so it is frozen and not counted."""
    def __init__(self, in_dim=256):
        super().__init__()
        self.qgaff = QGAFFModel(in_dim=in_dim, n_qubits=4, embed_dim=Z_DIM, num_classes=11)
        for p in self.qgaff.classifier.parameters():
            p.requires_grad_(False)

    def forward(self, g):
        embed, _ = self.qgaff(g)
        return F.normalize(embed, dim=1)


class ZLinear(nn.Module):
    """V1 control: z = L2-normalised BN(Linear(256 -> 32)) of the GAP feature."""
    def __init__(self, in_dim=256):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(in_dim, Z_DIM), nn.BatchNorm1d(Z_DIM))

    def forward(self, g):
        return F.normalize(self.proj(g), dim=1)


class ScaleAdapter(nn.Module):
    """Eq. 15 for one scale. W2 = 0, b2 = -4  ->  a_s = sigmoid(-4) ≈ 0.018 at start."""
    def __init__(self, c_s):
        super().__init__()
        self.fc1 = nn.Linear(Z_DIM, HIDDEN)
        self.fc2 = nn.Linear(HIDDEN, c_s)
        nn.init.zeros_(self.fc2.weight)
        nn.init.constant_(self.fc2.bias, -4.0)

    def forward(self, z):
        return torch.sigmoid(self.fc2(F.relu(self.fc1(z))))


class QGAFFAdapter(nn.Module):
    def __init__(self, z_kind, channels, gap_dim=256, zero=False):
        super().__init__()
        self.z_kind, self.zero = z_kind, zero
        self.z = ZQGAFF(gap_dim) if z_kind == "qgaff" else ZLinear(gap_dim)
        self.scales = nn.ModuleList(ScaleAdapter(c) for c in channels)
        self._gap = None
        self.record = False
        self.stats = [[] for _ in channels]      # per scale: list of (B, C_s) attention tensors

    def attention(self):
        z = self.z(self._gap)
        return [s(z) for s in self.scales]

    def refine(self, feats):
        if self.zero:                             # V3: a_s = 0  ->  F'_s = F_s * (1 + 0)
            a = [torch.zeros(f.shape[0], f.shape[1], dtype=f.dtype, device=f.device) for f in feats]
        else:
            a = self.attention()
        if self.record:
            for k, ak in enumerate(a):
                self.stats[k].append(ak.detach().cpu())
        return [f * (1 + ak[:, :, None, None]) for f, ak in zip(feats, a)]   # Eq. 16


def detect_channels(det_model):
    """Channel counts of the three Detect inputs and of the layer-8 output, read from the model (not assumed)."""
    head = det_model.model[-1]
    feats = {}
    def pre(m, args):                      # hooks must return None, or they replace the layer's input/output
        feats["x"] = [t.shape[1] for t in args[0]]
    def post(m, i, o):
        feats["g"] = o.shape[1]
    hk = head.register_forward_pre_hook(pre)
    hg = det_model.model[GAP_LAYER].register_forward_hook(post)
    was = det_model.training
    det_model.eval()
    with torch.no_grad():
        det_model(torch.zeros(1, 3, 64, 64))
    det_model.train(was)
    hk.remove(); hg.remove()
    return feats["x"], feats["g"]


def attach(det_model, adapter):
    """Register the two hooks; returns the handles."""
    def gap_hook(m, inp, out):
        adapter._gap = out.mean(dim=(2, 3))
    def detect_pre_hook(m, args):
        return (adapter.refine(list(args[0])),) + tuple(args[1:])
    return [det_model.model[GAP_LAYER].register_forward_hook(gap_hook),
            det_model.model[-1].register_forward_pre_hook(detect_pre_hook)]


def build(det_model, variant):
    """variant: V1 (linear z) | V2 (QGAFF z) | V3 (zeroed adapter, QGAFF z)."""
    channels, gap_dim = detect_channels(det_model)
    ad = QGAFFAdapter("linear" if variant == "V1" else "qgaff", channels, gap_dim, zero=(variant == "V3"))
    return ad, channels, gap_dim


def n_trainable(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
