"""
PyTorch CUDA Deep Learning Architectures for Full-Scale Inverse MS (256k molecules, 2,214-bit FP).

Three genuinely diverse architectures designed for GTX 1650 Ti (4GB VRAM) with AMP FP16:
  1. DeepResNetMLP: Wide & deep Pre-LN Residual MLP over 1,864-dim V2 EI-MS domain features.
  2. SpecCNNResNet: Multi-scale 1D-CNN (kernels 3, 7, 15 capturing isotopes & CH2=14 series)
     with Squeeze-and-Excitation over raw spectrum & neutral-loss channels, fused with
     pairwise peak-difference and EI-MS statistical descriptors.
  3. PeakSetTransformer: Set-based Transformer Encoder over top-64 spectrum peaks with
     continuous sinusoidal m/z & neutral-loss positional encodings + multi-head self-attention
     + attention pooling, fused with global EI-MS domain descriptors.
"""

import math
import numpy as np
from numba import njit, prange
import torch
import torch.nn as nn
import torch.nn.functional as F


# ======================================================================
# Fast Numba extractor for Peak-Set Transformer inputs (Top-K peaks)
# ======================================================================
@njit(parallel=True, cache=False)
def extract_top_peaks(
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    max_peaks: int = 64,
):
    """
    Extract top-K peaks per spectrum sorted by intensity descending.
    Returns:
      peak_mz: (N, K) float32 (0 for padding)
      peak_int: (N, K) float32 (rel intensity in [0, 1], 0 for padding)
      peak_nl: (N, K) float32 (apparent_M+ - mz, >= 0, 0 for padding)
      peak_mask: (N, K) bool (True = padding, False = valid peak)
    """
    n = len(indptr) - 1
    peak_mz = np.zeros((n, max_peaks), dtype=np.float32)
    peak_int = np.zeros((n, max_peaks), dtype=np.float32)
    peak_nl = np.zeros((n, max_peaks), dtype=np.float32)
    peak_mask = np.ones((n, max_peaks), dtype=np.bool_)

    for i in prange(n):
        s = indptr[i]
        e = indptr[i + 1]
        if s >= e:
            continue
        max_i = 0.0
        for k in range(s, e):
            v = float(intensity[k])
            if v > max_i:
                max_i = v
        if max_i <= 0.0:
            continue

        # Apparent M+ (highest m/z with rel >= 0.5%)
        app_m = 0
        max_m = 0
        for k in range(s, e):
            m = int(mz[k])
            if m > max_m:
                max_m = m
            if float(intensity[k]) / max_i >= 0.005 and m > app_m:
                app_m = m
        if app_m == 0:
            app_m = max_m

        # Collect top-K peaks by intensity
        count = e - s
        if count <= max_peaks:
            for idx in range(count):
                m = int(mz[s + idx])
                rel = float(intensity[s + idx]) / max_i
                peak_mz[i, idx] = float(m)
                peak_int[i, idx] = rel
                nl = app_m - m
                peak_nl[i, idx] = float(nl) if nl > 0 else 0.0
                peak_mask[i, idx] = False
        else:
            # Partial selection: keep top max_peaks
            buf_m = np.zeros(max_peaks, dtype=np.int32)
            buf_r = np.zeros(max_peaks, dtype=np.float32)
            filled = 0
            min_idx = 0
            min_val = 1e9
            for k in range(s, e):
                rel = float(intensity[k]) / max_i
                m = int(mz[k])
                if filled < max_peaks:
                    buf_m[filled] = m
                    buf_r[filled] = rel
                    if rel < min_val:
                        min_val = rel
                        min_idx = filled
                    filled += 1
                elif rel > min_val:
                    buf_m[min_idx] = m
                    buf_r[min_idx] = rel
                    min_val = buf_r[0]
                    min_idx = 0
                    for t in range(1, max_peaks):
                        if buf_r[t] < min_val:
                            min_val = buf_r[t]
                            min_idx = t
            for idx in range(max_peaks):
                m = buf_m[idx]
                peak_mz[i, idx] = float(m)
                peak_int[i, idx] = buf_r[idx]
                nl = app_m - m
                peak_nl[i, idx] = float(nl) if nl > 0 else 0.0
                peak_mask[i, idx] = False

    return peak_mz, peak_int, peak_nl, peak_mask


# ======================================================================
# Model A: Deep Pre-LN ResNet-MLP
# ======================================================================
class _PreLNResBlock(nn.Module):
    def __init__(self, dim: int, dropout: float = 0.2):
        super().__init__()
        self.ln = nn.LayerNorm(dim)
        self.fc1 = nn.Linear(dim, dim)
        self.fc2 = nn.Linear(dim, dim)
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.ln(x)
        h = F.gelu(self.fc1(h))
        h = self.drop(h)
        h = self.fc2(h)
        h = self.drop(h)
        return x + h


class DeepResNetMLP(nn.Module):
    def __init__(
        self,
        in_dim: int = 1864,
        out_dim: int = 2214,
        hidden_dim: int = 1536,
        n_blocks: int = 4,
        dropout: float = 0.2,
        input_dropout: float = 0.08,
    ):
        super().__init__()
        self.input_dropout = input_dropout
        self.in_proj = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.blocks = nn.ModuleList([_PreLNResBlock(hidden_dim, dropout) for _ in range(n_blocks)])
        self.out_ln = nn.LayerNorm(hidden_dim)
        self.head = nn.Linear(hidden_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training and self.input_dropout > 0:
            x = F.dropout(x, p=self.input_dropout, training=True)
            # Mild multiplicative intensity jitter
            x = x * (1.0 + 0.04 * torch.randn_like(x))
        h = self.in_proj(x)
        for blk in self.blocks:
            h = blk(h)
        return self.head(self.out_ln(h))


# ======================================================================
# Model B: Multi-Scale 1D-CNN + Squeeze-and-Excitation + Domain Fusion
# ======================================================================
class _SEConvBlock1D(nn.Module):
    def __init__(self, in_ch: int, out_ch: int, kernel_size: int = 5, stride: int = 2, dropout: float = 0.1):
        super().__init__()
        pad = kernel_size // 2
        self.conv1 = nn.Conv1d(in_ch, out_ch, kernel_size, stride=stride, padding=pad, bias=False)
        self.bn1 = nn.BatchNorm1d(out_ch)
        self.conv2 = nn.Conv1d(out_ch, out_ch, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm1d(out_ch)
        self.se = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(out_ch, max(16, out_ch // 4)),
            nn.GELU(),
            nn.Linear(max(16, out_ch // 4), out_ch),
            nn.Sigmoid(),
        )
        self.skip = (
            nn.Sequential(nn.Conv1d(in_ch, out_ch, 1, stride=stride, bias=False), nn.BatchNorm1d(out_ch))
            if (in_ch != out_ch or stride != 1)
            else nn.Identity()
        )
        self.drop = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.gelu(self.bn1(self.conv1(x)))
        h = self.drop(h)
        h = self.bn2(self.conv2(h))
        w = self.se(h).unsqueeze(-1)
        h = h * w
        return F.gelu(h + self.skip(x))


class SpecCNNResNet(nn.Module):
    """
    Takes the standardized 1864-dim V2 vector and splits it back into structured 1D signals:
      - spec_ch: [sqrt_spec(650), log_mass_spec(650)] -> (B, 2, 650) -> Multi-scale 1D-CNN
      - nl_ch:   [neutral_loss(300)]                  -> (B, 1, 300) -> Multi-scale 1D-CNN
      - tab:     [pairwise_diff(200), domain_stats(64)] -> (B, 264) -> MLP
      - Plus a global skip projection of the full 1864-dim vector so exact m/z bins are preserved!
    """

    def __init__(self, out_dim: int = 2214, dropout: float = 0.2):
        super().__init__()
        # Multi-scale stem for 2-channel spectrum (k=3 isotope, k=7 cluster, k=15 CH2=14 series)
        self.spec_k3 = nn.Conv1d(2, 32, kernel_size=3, padding=1)
        self.spec_k7 = nn.Conv1d(2, 32, kernel_size=7, padding=3)
        self.spec_k15 = nn.Conv1d(2, 32, kernel_size=15, padding=7)
        self.spec_bn = nn.BatchNorm1d(96)
        self.spec_blocks = nn.Sequential(
            _SEConvBlock1D(96, 128, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(128, 192, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(192, 256, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(256, 256, kernel_size=3, stride=2, dropout=0.1),
        )

        # Multi-scale stem for Neutral Loss (300)
        self.nl_k3 = nn.Conv1d(1, 24, kernel_size=3, padding=1)
        self.nl_k15 = nn.Conv1d(1, 24, kernel_size=15, padding=7)
        self.nl_bn = nn.BatchNorm1d(48)
        self.nl_blocks = nn.Sequential(
            _SEConvBlock1D(48, 96, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(96, 128, kernel_size=5, stride=2, dropout=0.1),
            _SEConvBlock1D(128, 160, kernel_size=3, stride=2, dropout=0.1),
        )

        # Pairwise diff (200) + global stats (64) + exact-bin residual skip (1864)
        self.tab_proj = nn.Sequential(
            nn.Linear(264, 512),
            nn.LayerNorm(512),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.bin_skip = nn.Sequential(
            nn.Linear(1864, 768),
            nn.LayerNorm(768),
            nn.GELU(),
            nn.Dropout(dropout),
        )

        # Pooled dims: spec(256*2=512) + nl(160*2=320) + tab(512) + bin_skip(768) = 2112 -> 1280
        self.fuse = nn.Sequential(
            nn.Linear(512 + 320 + 512 + 768, 1280),
            nn.LayerNorm(1280),
            nn.GELU(),
            nn.Dropout(dropout),
        )
        self.res1 = _PreLNResBlock(1280, dropout)
        self.res2 = _PreLNResBlock(1280, dropout)
        self.out_ln = nn.LayerNorm(1280)
        self.head = nn.Linear(1280, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.training:
            x = F.dropout(x, p=0.06, training=True)

        spec = torch.stack([x[:, :650], x[:, 650:1300]], dim=1)  # (B, 2, 650)
        nl = x[:, 1300:1600].unsqueeze(1)  # (B, 1, 300)
        tab = x[:, 1600:]  # (B, 264)

        hs = F.gelu(self.spec_bn(torch.cat([self.spec_k3(spec), self.spec_k7(spec), self.spec_k15(spec)], dim=1)))
        hs = self.spec_blocks(hs)
        hs_pool = torch.cat([hs.mean(dim=-1), hs.amax(dim=-1)], dim=1)  # (B, 512)

        hn = F.gelu(self.nl_bn(torch.cat([self.nl_k3(nl), self.nl_k15(nl)], dim=1)))
        hn = self.nl_blocks(hn)
        hn_pool = torch.cat([hn.mean(dim=-1), hn.amax(dim=-1)], dim=1)  # (B, 320)

        ht = self.tab_proj(tab)
        hb = self.bin_skip(x)

        h = self.fuse(torch.cat([hs_pool, hn_pool, ht, hb], dim=1))
        h = self.res2(self.res1(h))
        return self.head(self.out_ln(h))


# ======================================================================
# Model C: Peak-Set Transformer (Sinusoidal m/z + Multi-Head Self-Attention)
# ======================================================================
class _SinusoidalMassEncoding(nn.Module):
    """Continuous sinusoidal encoding for m/z and neutral loss values (MassSpecGym/DreaMS style)."""

    def __init__(self, dim: int, min_period: float = 2.0, max_period: float = 1000.0):
        super().__init__()
        half = dim // 2
        freqs = torch.exp(
            torch.linspace(math.log(2 * math.pi / max_period), math.log(2 * math.pi / min_period), half)
        )
        self.register_buffer("freqs", freqs)

    def forward(self, vals: torch.Tensor) -> torch.Tensor:
        # vals: (B, K) -> (B, K, dim)
        ang = vals.unsqueeze(-1) * self.freqs
        return torch.cat([torch.sin(ang), torch.cos(ang)], dim=-1)


class PeakSetTransformer(nn.Module):
    """
    Set Transformer over top-64 mass spectrum peaks + global EI-MS domain stats.
    Learns arbitrary long-range peak-to-peak interactions via Multi-Head Self-Attention.
    """

    def __init__(
        self,
        out_dim: int = 2214,
        d_model: int = 256,
        nhead: int = 8,
        num_layers: int = 4,
        stat_dim: int = 64,
        dropout: float = 0.15,
    ):
        super().__init__()
        self.mz_enc = _SinusoidalMassEncoding(128, min_period=1.5, max_period=800.0)
        self.nl_enc = _SinusoidalMassEncoding(64, min_period=1.5, max_period=500.0)
        self.mod14_emb = nn.Embedding(14, 16)
        # Peak input dim = 128 (mz) + 64 (nl) + 16 (mod14) + 5 (sqrt_i, log_i, mz/500, nl/500, parity) = 213
        self.peak_proj = nn.Sequential(
            nn.Linear(213, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        self.global_token_proj = nn.Sequential(
            nn.Linear(stat_dim, d_model),
            nn.LayerNorm(d_model),
            nn.GELU(),
        )
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=d_model * 4,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers, enable_nested_tensor=False)

        # Multi-query attention pooling (4 learned queries -> 4*d_model = 1024)
        self.pool_queries = nn.Parameter(torch.randn(1, 4, d_model) * 0.02)
        self.pool_attn = nn.MultiheadAttention(d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.pool_ln = nn.LayerNorm(d_model)

        self.head = nn.Sequential(
            nn.Linear(d_model * 5, 1280),
            nn.LayerNorm(1280),
            nn.GELU(),
            nn.Dropout(dropout),
            _PreLNResBlock(1280, dropout),
            nn.LayerNorm(1280),
            nn.Linear(1280, out_dim),
        )

    def forward(
        self,
        peak_mz: torch.Tensor,
        peak_int: torch.Tensor,
        peak_nl: torch.Tensor,
        peak_mask: torch.Tensor,
        stats: torch.Tensor,
    ) -> torch.Tensor:
        B, K = peak_mz.shape
        if self.training:
            # Peak dropout augmentation (drop 8% of valid peaks randomly)
            drop_p = (torch.rand_like(peak_int) < 0.08) & (~peak_mask)
            # Keep at least first peak (strongest)
            drop_p[:, 0] = False
            peak_mask = peak_mask | drop_p
            # Intensity jitter
            peak_int = torch.clamp(peak_int * (1.0 + 0.05 * torch.randn_like(peak_int)), 0.0, 1.0)

        mz_e = self.mz_enc(peak_mz)
        nl_e = self.nl_enc(peak_nl)
        m14 = self.mod14_emb((peak_mz.long() % 14).clamp(0, 13))
        scalars = torch.stack(
            [
                torch.sqrt(peak_int.clamp(min=0.0)),
                torch.log1p(100.0 * peak_int.clamp(min=0.0)) / 4.6,
                peak_mz / 500.0,
                peak_nl / 500.0,
                (peak_mz.long() & 1).float(),
            ],
            dim=-1,
        )
        tok = self.peak_proj(torch.cat([mz_e, nl_e, m14, scalars], dim=-1))

        # Prepend global CLS token derived from domain stats
        cls_tok = self.global_token_proj(stats).unsqueeze(1)  # (B, 1, D)
        seq = torch.cat([cls_tok, tok], dim=1)  # (B, K+1, D)
        cls_mask = torch.zeros((B, 1), dtype=torch.bool, device=peak_mask.device)
        full_mask = torch.cat([cls_mask, peak_mask], dim=1)

        enc = self.encoder(seq, src_key_padding_mask=full_mask)
        cls_out = enc[:, 0, :]  # (B, D)

        # Multi-query attention pooling over encoded sequence
        q = self.pool_queries.expand(B, -1, -1)
        pooled, _ = self.pool_attn(q, enc, enc, key_padding_mask=full_mask, need_weights=False)
        pooled = self.pool_ln(pooled).reshape(B, -1)  # (B, 4*D)

        return self.head(torch.cat([cls_out, pooled], dim=1))
