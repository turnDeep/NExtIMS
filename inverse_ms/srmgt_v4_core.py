"""Research components for SR-MGT v4. These do not replace the v3 trainer.
The forward net predicts each molecule independently. Competitors enter only in the loss.
"""

import torch
from torch.nn import functional as F


def _relative(x):
    return x.float() / x.float().amax(-1, keepdim=True).clamp_min(1e-12)


def _views(x):
    if x.ndim != 2:
        raise ValueError("expected spectra with shape [batch,mz]")
    x = _relative(x)
    mz = torch.arange(1, x.shape[-1] + 1, device=x.device, dtype=torch.float32)
    # Preserve exact zeros and bound the derivative of sqrt around zero.
    root = (x.clamp_min(1e-16) * mz).sqrt() * (x > 0)
    return [F.normalize(z, dim=-1) for z in (x, root, torch.log1p(100 * x))]


def score_matrix(observed, predicted):
    """Rows = single measured queries, columns = structure-only predictions.
    Uses the same nominal m/z origin, normalizations and weights as rank_v31.views.
    Input must have finite, nonnegative, nonempty spectra, with zero at missing bins.
    """
    with torch.autocast(device_type=observed.device.type, enabled=False):
        q, p = _views(observed), _views(predicted)
        return sum(w * (a @ b.T) for w, a, b in zip((0.35, 0.35, 0.30), q, p))


def retrieval_loss(
    observed, predicted, positive, eligible=None, temperature=0.04, weight=None
):
    """Per-query set likelihood. Include positives and at least one negative per row.
    Deduplicate columns by connectivity key first. Mask known ambiguous decoys with eligible.
    Empty-positive rows must not be used as positives. Reduce them upstream.
    """
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    s = score_matrix(observed, predicted)
    if positive.shape != s.shape or positive.dtype != torch.bool:
        raise ValueError("positive must be a boolean [query,candidate] mask")
    if eligible is None:
        eligible = torch.ones_like(positive)
    if eligible.shape != s.shape or eligible.dtype != torch.bool:
        raise ValueError("eligible mask does not match score matrix")
    if (
        (positive & ~eligible).any()
        or not positive.any(1).all()
        or not (eligible & ~positive).any(1).all()
    ):
        raise ValueError("all queries need eligible positives and negatives")
    z = s / temperature
    numerator = z.masked_fill(~positive, -torch.inf).logsumexp(1)
    denominator = z.masked_fill(~eligible, -torch.inf).logsumexp(1)
    loss = denominator - numerator
    if weight is None:
        return loss.mean()
    if weight.shape != loss.shape or (weight < 0).any() or not (weight.sum() > 0):
        raise ValueError("query weights must be nonnegative with positive sum")
    return (loss * weight).sum() / weight.sum()


def dominant_peak_loss(predicted, target, temperature=0.20, relative_band=0.90):
    """Soft supervision for near-ties at the observed maximum, not a fixed list of masses.
    Apply only to positives and to adequately measured spectra.
    """
    if not 0 < relative_band <= 1 or temperature <= 0:
        raise ValueError("invalid band or temperature")
    p = _relative(predicted)
    y = _relative(target)
    t = y * (y >= relative_band)
    if not (t.sum(-1) > 0).all():
        raise ValueError("empty observation")
    t = t / t.sum(-1, keepdim=True)
    logits = torch.log(p + 0.01) / temperature
    return -(t * F.log_softmax(logits, -1)).sum(-1).mean()


def route_step(
    mass,
    valid,
    flow,
    stop_logits,
    edge_logits,
    edge_mask,
    secondary_logits,
    lo=12,
    hi=1000,
):
    """One budget-constrained update BEFORE the instrument response.
    mass, valid, flow and stop_logits: [B,K]. Integer masses are nominal.
    edge_logits and edge_mask: [B,K,K], parent first, then daughter. Construct
    the edge mask from connected, strictly smaller valid substructures.
    secondary_logits: [B,K,1+L], first category = any explicit daughter,
    remaining L categories = terminal nominal neutral losses 1..L.
    Returns terminal intact intensity, child inflow, terminal loss intensities
    and their m/z bins. Invalid bins have zero intensity and are clamped for scatter.
    """
    if (
        flow.shape != mass.shape
        or valid.shape != mass.shape
        or stop_logits.shape != mass.shape
    ):
        raise ValueError("per-node shape")
    if (
        edge_logits.shape != (*mass.shape, mass.shape[1])
        or edge_mask.shape != edge_logits.shape
    ):
        raise ValueError("edge shape")
    if secondary_logits.shape[:-1] != mass.shape or secondary_logits.shape[-1] < 2:
        raise ValueError("loss shape")
    if valid.dtype != torch.bool or edge_mask.dtype != torch.bool:
        raise TypeError("masks must be boolean")
    if mass.is_floating_point():
        raise TypeError("use integer nominal masses")
    with torch.autocast(device_type=mass.device.type, enabled=False):
        active = valid & (mass >= lo) & (mass <= hi)
        if ((~active) & (flow != 0)).any() or (flow < 0).any():
            raise ValueError("invalid incoming intensity")
        ok = (
            edge_mask
            & active[:, :, None]
            & active[:, None, :]
            & (mass[:, :, None] > mass[:, None, :])
        )
        has_child = ok.any(-1, keepdim=True)
        dest = mass[..., None] - torch.arange(
            1, secondary_logits.shape[-1], device=mass.device
        )
        loss_valid = active[..., None] & (dest >= lo) & (dest <= hi)
        allowed = torch.cat((has_child, loss_valid), -1)

        def safe_softmax(logits, mask):
            x = logits.float().masked_fill(~mask, -torch.inf)
            x = torch.where(mask.any(-1, keepdim=True), x, torch.zeros_like(x))
            return torch.softmax(x, -1) * mask

        branch = safe_softmax(secondary_logits, allowed)
        transition = safe_softmax(edge_logits, ok)
        stay = torch.where(allowed.any(-1), torch.sigmoid(stop_logits.float()), 1.0)
        retained = flow.float() * stay
        movable = flow.float() * (1 - stay)
        children = ((movable * branch[..., 0])[..., None] * transition).sum(1)
        losses = movable[..., None] * branch[..., 1:]
        return retained, children, losses, dest.clamp(lo, hi)


@torch.no_grad()
def check_budget(flow, retained, children, losses):
    torch.testing.assert_close(
        flow.float().sum(-1),
        retained.sum(-1) + children.sum(-1) + losses.sum((-2, -1)),
        rtol=1e-5,
        atol=1e-6,
    )
