"""Reference features for re-caching and training a new head. No checkpoint mutations."""

import numpy as np
import torch


def boundaries(adj, masks, ring=None):
    """Unpadded one-molecule input. Use exactly this routine for cache AND live paths.
    Returns (K,2) arrays u,v,bond_code,valid. Second slot is masked on single cuts.
    """
    a = np.asarray(adj)
    bits = np.asarray(masks, dtype=np.uint64)
    if a.ndim != 2 or a.shape[0] != a.shape[1] or a.shape[0] > 64 or bits.ndim != 1:
        raise ValueError(
            "expected square <=64 atom graph and one flat vector of uint64 masks"
        )
    if not np.array_equal(a, a.T) or a.diagonal().any() or np.any(a < 0):
        raise ValueError("expected an undirected simple graph")
    if len(a) < 64 and np.any(bits >> np.uint64(len(a))):
        raise ValueError("mask contains an atom outside the molecule")
    i, j = np.triu(a, 1).nonzero()
    cut = (
        ((bits[:, None] >> i.astype("uint64")) ^ (bits[:, None] >> j.astype("uint64")))
        & 1
    ).astype(bool)
    count = cut.sum(1)
    if np.any((count < 1) | (count > 2)):
        raise ValueError("expected a one- or two-bond cut")
    if ring is not None and not np.array_equal(count, 1 + np.asarray(ring, int)):
        raise ValueError("cut count disagrees with metadata")
    valid = np.arange(2) < count[:, None]
    # Repeat one true edge for padding to keep even masked teacher queries on real bonds.
    u, v = np.zeros_like(valid, int), np.zeros_like(valid, int)
    rows, slot = valid.nonzero()
    edge_idx = cut.nonzero()[1]
    u[rows, slot] = i[edge_idx]
    v[rows, slot] = j[edge_idx]
    for arr in (u, v):
        arr[~valid[:, 1], 1] = arr[~valid[:, 1], 0]
    return u, v, np.where(valid, a[u, v], 0), valid


def boundary_features(
    adj, u, v, valid, atom_h, bde_model, bde_state, rc_model, rc_state
):
    """Batched tensors. adj [B,N,N], u/v/valid [B,K,2], atom_h [B,N,D].
    bde_state = (hb,hgb); rc_state = (hr,hrm). Feed returned vectors through
    a shared edge MLP before masked aggregation, identical in both paths.
    """
    B, K, T = u.shape
    if T != 2 or u.shape != v.shape or v.shape != valid.shape:
        raise ValueError("u,v,valid need matching [B,K,2] shapes")
    bi = torch.arange(B, device=u.device).view(B, 1, 1)
    code = adj[bi, u, v].long()
    if ((code <= 0) & valid).any():
        raise ValueError("valid cut includes nonbond")
    b = bde_model.predict_bonds(*bde_state, adj, u.flatten(1), v.flatten(1)).reshape(
        B, K, T, 1
    )
    r = rc_model.predict_bonds(*rc_state, adj, u.flatten(1), v.flatten(1)).reshape(
        B, K, T, 2
    )
    ha, hb = atom_h[bi, u], atom_h[bi, v]
    bo = torch.nn.functional.one_hot(code, num_classes=9).float()
    q = torch.cat(
        [
            ha + hb,
            (ha - hb).abs(),
            bo,
            (b.float() - 90) / 25,
            (r[..., 0:1].float() - 1) * 2,
            r[..., 1:].float() * 15,
        ],
        -1,
    )
    return q.masked_fill(~valid.unsqueeze(-1), 0)


def masked_min(x, valid, dim):
    # No zero padding bias for dWBO when all the true values happen to be positive.
    m = x.masked_fill(~valid, float("inf")).amin(dim=dim)
    return torch.where(valid.any(dim=dim), m, torch.zeros_like(m))


def pool_edges(x, valid):
    """x [B,K,2,H] after shared MLP. No assumptions of additive energies."""
    keep = valid.unsqueeze(-1)
    summed = x.masked_fill(~keep, 0).sum(-2)
    return torch.cat(
        [
            summed,
            masked_min(x, keep, -2),
            -masked_min(-x, keep, -2),
            keep.sum(-2).to(x.dtype),
        ],
        -1,
    )
