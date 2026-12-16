"""Research prototype for shortlisting isomers. No target compound constants or weights.
Features are per-structure event vectors aligned by nominal m/z. Only the comparison
and loss consume a measured spectrum. Does not change a standalone forward prediction.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def pool_events(event, mz, valid, bins=1000):
    """Mask-aware average pool and log multiplicity. One input row per event.
    Event vectors must carry structure context (e.g. boundary and retained component).
    Output bin i corresponds to m/z i+1.
    """
    b, k, d = event.shape
    if mz.shape != (b, k) or valid.shape != (b, k):
        raise ValueError("event shape")
    valid = valid & (mz >= 1) & (mz <= bins)
    idx = (mz.long() - 1).clamp(0, bins - 1).unsqueeze(-1)
    count = event.new_zeros((b, bins, 1)).scatter_add_(
        1, idx, valid[..., None].to(event.dtype)
    )
    total = event.new_zeros((b, bins, d)).scatter_add_(
        1, idx.expand(-1, -1, d), event.masked_fill(~valid[..., None], 0)
    )
    return torch.cat((total / count.clamp_min(1), torch.log1p(count)), -1)


def transform(curves):
    # Supply the full spectrum, including any unreported bins as zeros.
    y = curves.float().clamp_min(0)
    return torch.log1p(100 * y / y.amax(-1, keepdim=True).clamp_min(1e-8))


def mean_over(x, ok):
    if not ok.any(-1).all():
        raise ValueError("no eligible bins for one or more pairs")
    return x.masked_fill(~ok, 0).sum(-1) / ok.sum(-1)


class PairDelta(nn.Module):
    """Inputs za, zb [B,L,D], forward spectra fa,fb [B,L], eligible mask [B,L].
    No dropout inside the head. A/B exchange exactly negates the comparison.
    """

    def __init__(self, d, hidden=64):
        super().__init__()
        self.enc = nn.Sequential(
            nn.Linear(d + 1, hidden), nn.SiLU(), nn.Linear(hidden, hidden)
        )
        self.out = nn.Sequential(
            nn.Linear(3 * hidden, hidden), nn.SiLU(), nn.Linear(hidden, 3)
        )
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)

    def forward(self, za, zb, fa, fb):
        a, b = transform(fa), transform(fb)
        ha = self.enc(torch.cat([za, a.unsqueeze(-1)], -1))
        hb = self.enc(torch.cat([zb, b.unsqueeze(-1)], -1))
        shared = [ha + hb, (ha - hb).abs()]
        pa = self.out(torch.cat(shared + [ha - hb], -1))
        pb = self.out(torch.cat(shared + [hb - ha], -1))
        delta = a - b + 0.5 * (pa[..., 0] - pb[..., 0])
        mid = 0.5 * (a + b) + 0.5 * (pa[..., 1] + pb[..., 1])
        scale = 0.1 + F.softplus(0.5 * (pa[..., 2] + pb[..., 2]))
        return delta, mid, scale

    @staticmethod
    def evidence(y, state, ok):
        delta, mid, scale = state
        # Positive favors A. The same candidate-defined mask must be used in both directions.
        # Average per-bin Gaussian log-likelihood ratio, not calibrated posterior odds.
        return mean_over((transform(y) - mid) * delta / (scale * scale), ok)

    @classmethod
    def loss(cls, ya, yb, state, ok):
        delta, mid, scale = state
        a, b = transform(ya), transform(yb)
        reg = (
            0.5
            * ((a - mid - delta * 0.5).square() + (b - mid + delta * 0.5).square())
            / scale.square()
            + 2 * scale.log()
        )
        contrast = F.smooth_l1_loss(delta, a - b, reduction="none")
        cls_loss = 0.5 * (
            F.softplus(-cls.evidence(ya, state, ok))
            + F.softplus(cls.evidence(yb, state, ok))
        )
        return (mean_over(reg + contrast, ok) + cls_loss).mean()
