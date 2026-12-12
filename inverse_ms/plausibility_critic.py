"""
Lightweight Local-Environment Chemical Plausibility Critic (NExtIMS v2.2)
=========================================================================
Trained on real synthetic (ChEMBL 37) + plant/natural-product biosynthesis
(COCONUT 2.0) + NIST17 Train molecules vs GraphGA-mutated negatives.

- ZERO PubChem lookup at inference (100% offline-ready!).
- Strictly LOCAL chemical-environment features (Radius-1 + Radius-2 Morgan
  counts + 12 general ring/aromaticity/sp3 descriptors) so novel valid
  combinations pass while synthetically/biosynthetically broken structures
  (dearomatization, weird strained/unnatural local motifs) are pruned.
- Seamlessly loads both FP32 (.pt) and INT8 per-row quantized (*_int8.pt, ~1.06 MB zipped).
"""

from pathlib import Path
from typing import List, Optional, Set, Tuple, Union

import numpy as np
import torch
import torch.nn as nn
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors

RDLogger.DisableLog("rdApp.*")

from eval_universal_graph_search import universal_atomic_neighbors

_FP_R1 = rdFingerprintGenerator.GetMorganGenerator(radius=1, fpSize=1024, includeChirality=False)
_FP_R2 = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=False)


def safe_universal_neighbors(
    smi: str,
    est_mw: float,
    seen_iks: Set[str],
    max_mw_diff: float = 18.0,
) -> List[Tuple[str, str, float]]:
    """
    Universal 5-op atomic/bond graph neighbors with ONE universal organic stability guard:
    NEVER destroys an existing aromatic ring (forbids dearomatization).
    """
    mol = Chem.MolFromSmiles(smi)
    if mol is None:
        return []
    parent_arom = rdMolDescriptors.CalcNumAromaticRings(mol)
    raw = universal_atomic_neighbors(smi, est_mw, seen_iks, max_mw_diff=max_mw_diff)
    if parent_arom <= 0:
        return raw
    out = []
    for csmi, ik, mw in raw:
        m = Chem.MolFromSmiles(csmi)
        if m is not None and rdMolDescriptors.CalcNumAromaticRings(m) >= parent_arom:
            out.append((csmi, ik, mw))
    return out


def featurize_local_plausibility(smi: str) -> Optional[np.ndarray]:
    """3084-dim strictly local chemical-environment representation (zero global memorization)."""
    m = Chem.MolFromSmiles(smi)
    if m is None or m.GetNumHeavyAtoms() < 4:
        return None
    f1 = np.log1p(_FP_R1.GetCountFingerprintAsNumPy(m).astype(np.float32))
    f2 = np.log1p(_FP_R2.GetCountFingerprintAsNumPy(m).astype(np.float32))
    n_ha = max(1, m.GetNumHeavyAtoms())
    ri = m.GetRingInfo()
    small_rings = sum(1 for r in ri.AtomRings() if len(r) in (3, 4))
    large_rings = sum(1 for r in ri.AtomRings() if len(r) >= 8)
    desc = np.array([
        n_ha / 40.0,
        rdMolDescriptors.CalcNumRings(m) / 6.0,
        rdMolDescriptors.CalcNumAromaticRings(m) / 4.0,
        rdMolDescriptors.CalcNumAliphaticRings(m) / 4.0,
        rdMolDescriptors.CalcFractionCSP3(m),
        rdMolDescriptors.CalcNumRotatableBonds(m) / 15.0,
        rdMolDescriptors.CalcNumBridgeheadAtoms(m) / 4.0,
        rdMolDescriptors.CalcNumSpiroAtoms(m) / 4.0,
        rdMolDescriptors.CalcNumHeteroatoms(m) / n_ha,
        rdMolDescriptors.CalcTPSA(m) / 150.0,
        small_rings / 4.0,
        large_rings / 4.0,
    ], dtype=np.float32)
    return np.concatenate([f1, f2, desc])


class ChemPlausibilityNet(nn.Module):
    """Lightweight Local-Environment Chemical Plausibility Critic."""

    def __init__(self, in_dim: int = 3084, hidden: int = 384, dropout: float = 0.25):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.LayerNorm(hidden),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden, hidden // 2),
            nn.LayerNorm(hidden // 2),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden // 2, 1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x).squeeze(-1)

    @torch.no_grad()
    def score_batch(self, smiles_list: List[str], device: torch.device) -> np.ndarray:
        feats, idx = [], []
        for i, s in enumerate(smiles_list):
            v = featurize_local_plausibility(s)
            if v is not None:
                feats.append(v)
                idx.append(i)
        out = np.zeros(len(smiles_list), dtype=np.float32)
        if not feats:
            return out
        x = torch.from_numpy(np.asarray(feats, dtype=np.float32)).to(device)
        probs = torch.sigmoid(self(x)).cpu().numpy()
        for i, p in zip(idx, probs):
            out[i] = float(p)
        return out


def load_plausibility_critic(ckpt_path: Union[str, Path], device: torch.device) -> ChemPlausibilityNet:
    """Loads either FP32 (.pt) or per-row INT8 quantized (*_int8.pt) ChemPlausibilityNet."""
    raw = torch.load(str(ckpt_path), map_location="cpu", weights_only=True)
    sd = {}
    q_bases = {k[:-3] for k in raw.keys() if k.endswith("__q")}
    for base in q_bases:
        sd[base] = raw[base + "__q"].float() * raw[base + "__s"].float().unsqueeze(1)
    for k, v in raw.items():
        if k.endswith("__q") or k.endswith("__s"):
            continue
        sd[k] = v.float() if v.is_floating_point() else v
    model = ChemPlausibilityNet().to(device)
    model.load_state_dict(sd)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model
