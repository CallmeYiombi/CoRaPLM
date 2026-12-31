"""Small predictor modules; no pretrained weights or additional packages needed."""
import math

import torch
from torch import nn
from torch.nn import functional as F


class LocalResidualAdapter(nn.Module):
    """Parallel 3/5-residue convolutions with a small residual initialization."""

    def __init__(self, hidden_size, bottleneck=128, dropout=0.1):
        super().__init__()
        self.norm = nn.LayerNorm(hidden_size)
        self.down = nn.Linear(hidden_size, bottleneck)
        self.conv3 = nn.Conv1d(bottleneck, bottleneck, 3, padding=1)
        self.conv5 = nn.Conv1d(bottleneck, bottleneck, 5, padding=2)
        self.up = nn.Linear(bottleneck * 2, hidden_size)
        self.dropout = nn.Dropout(dropout)
        self.scale = nn.Parameter(torch.tensor(0.1))

    def forward(self, hidden, residue_mask):
        mask = residue_mask.unsqueeze(-1).to(hidden.dtype)
        local = (F.gelu(self.down(self.norm(hidden))) * mask).transpose(1, 2)
        local = torch.cat([F.gelu(self.conv3(local)), F.gelu(self.conv5(local))], dim=1)
        update = self.up(local.transpose(1, 2)) * mask
        return hidden + self.scale * self.dropout(update)


class HybridPool(nn.Module):
    """Feature-wise gate between masked mean and rationale-weighted pooling.

    Both paths remain visible to the predictor. Selector scores alone must not
    be interpreted as a complete attribution of the resulting prediction.
    """

    def __init__(self, hidden_size):
        super().__init__()
        self.gate_logits = nn.Parameter(torch.zeros(hidden_size))

    def forward(self, hidden, scores, residue_mask):
        # Accumulate in FP32 even during BF16 autocast.
        mask = residue_mask.float()
        weights = scores.float() * mask
        values = hidden.float()
        mean = (values * mask.unsqueeze(-1)).sum(1) / mask.sum(1, keepdim=True).clamp_min(1)
        rationale = (values * weights.unsqueeze(-1)).sum(1) / weights.sum(1, keepdim=True).clamp_min(1e-6)
        gate = self.gate_logits.sigmoid()
        return (gate * rationale + (1 - gate) * mean).to(hidden.dtype)


class LayerMix(nn.Module):
    """Learned scalar mix over all backbone layers.

    ESM-2 is pretrained with a masked-LM objective, so its final layer is
    specialised for token reconstruction. Intermediate layers usually carry
    more task-general structure. One softmax-weighted scalar per layer lets the
    predictor choose; the initialisation puts ~0.98 of the mass on the last
    layer, so training starts from the previous behaviour and can move away
    from it. Cost: num_layers + 1 scalars.
    """

    def __init__(self, num_layers):
        super().__init__()
        init = torch.zeros(num_layers)
        # Put 50/51 ~= 0.98 of the softmax mass on the last layer regardless of
        # depth: exp(init[-1]) = 50 * (num_layers - 1) balances against the
        # num_layers - 1 remaining entries, which each sit at exp(0) = 1.
        init[-1] = math.log(50.0 * max(num_layers - 1, 1))
        self.weights = nn.Parameter(init)

    def forward(self, hidden_states):
        # Accumulate instead of stacking. torch.stack would materialise
        # num_layers x B x T x H in one tensor (~1.3 GB for 31 layers at
        # B=16, T=1022, H=640 in fp32) and autograd would hold it until the
        # backward pass. Neither the per-layer product nor the running sum is
        # needed by backward (mul needs the layer output, which the backbone
        # already keeps; add needs nothing), so the loop peaks at roughly two
        # B x T x H tensors.
        weights = torch.softmax(self.weights.float(), dim=0)
        mixed = None
        for index, layer in enumerate(hidden_states):
            term = (layer * weights[index].to(layer.dtype)).float()
            mixed = term if mixed is None else mixed + term
        return mixed.to(hidden_states[-1].dtype)
