"""
Publication-Grade Headless 2D Chemical Structure Renderer for NExtIMS v2.0 De Novo JSON output.

100% X11-Free / Docker-Safe (ZERO `rdkit.Chem.Draw` / ZERO `libXrender.so.1`):
  - Uses RDKit `AllChem.Compute2DCoords` + ChemDraw-style geometry:
      * Ring-interior offset & shortened inner double bonds (toward exact ring centroid)
      * Bond-length-normalized spacing (identical crisp proportions for small & large molecules)
      * Endpoint bond trimming at heteroatoms (clean open junctions, no ugly box clipping)
      * Round line caps/joins for seamless ring vertices
      * Standard CPK heteroatom coloring & implicit H formatting (OH, NH, NH2, etc.)

Outputs:
  1. High-resolution PNG grid (`*_topK.png`)
  2. Scalable vector SVG grid (`*_topK.svg`)
  3. Multi-molecule 2D SDF (`*_topK.sdf`)
"""

import argparse
import json
import math
from pathlib import Path
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem

ATOM_COLORS = {
    "C": "#1A1A1A",
    "O": "#D62728",
    "N": "#1B6AC9",
    "S": "#B8860B",
    "P": "#E67E22",
    "F": "#27AE60",
    "Cl": "#27AE60",
    "Br": "#8B1A1A",
    "I": "#7D3C98",
    "Si": "#8C564B",
}


def _atom_label(atom: Chem.Atom) -> str:
    sym = atom.GetSymbol()
    if sym == "C":
        # Only label isolated methane or charged carbon
        if atom.GetDegree() == 0:
            return "CH4"
        fc = atom.GetFormalCharge()
        if fc != 0:
            sign = "+" if fc > 0 else "-"
            return f"C{sign}" if abs(fc) == 1 else f"C{abs(fc)}{sign}"
        return ""
    nh = atom.GetTotalNumHs()
    fc = atom.GetFormalCharge()
    h_str = "" if nh == 0 else ("H" if nh == 1 else f"H{nh}")
    c_str = "" if fc == 0 else (("+" if fc > 0 else "-") if abs(fc) == 1 else f"{abs(fc)}{'+' if fc > 0 else '-'}")
    return f"{sym}{h_str}{c_str}"


def _build_ring_centroids(mol: Chem.Mol, coords: np.ndarray) -> Dict[Tuple[int, int], np.ndarray]:
    """Map each ring bond (min(u,v), max(u,v)) to the centroid of its smallest containing ring."""
    ri = mol.GetRingInfo()
    bond_to_center: Dict[Tuple[int, int], Tuple[int, np.ndarray]] = {}
    for ring in ri.AtomRings():
        rlen = len(ring)
        center = coords[list(ring)].mean(axis=0)
        for k in range(rlen):
            u, v = ring[k], ring[(k + 1) % rlen]
            key = (u, v) if u < v else (v, u)
            if key not in bond_to_center or rlen < bond_to_center[key][0]:
                bond_to_center[key] = (rlen, center)
    return {k: v[1] for k, v in bond_to_center.items()}


def _trim_segment(p1: np.ndarray, p2: np.ndarray, trim1: float, trim2: float) -> Tuple[np.ndarray, np.ndarray]:
    dv = p2 - p1
    length = float(np.linalg.norm(dv))
    if length <= trim1 + trim2 + 1e-4:
        return p1, p2
    u_vec = dv / length
    return p1 + u_vec * trim1, p2 - u_vec * trim2


def draw_mol_on_ax(ax, mol: Chem.Mol, title: str):
    conf = mol.GetConformer()
    n_atoms = mol.GetNumAtoms()
    coords = np.array([[conf.GetAtomPosition(i).x, conf.GetAtomPosition(i).y] for i in range(n_atoms)], dtype=np.float64)

    # Compute median bond length (ChemDraw-consistent unit scale!)
    blens = []
    for b in mol.GetBonds():
        blens.append(float(np.linalg.norm(coords[b.GetBeginAtomIdx()] - coords[b.GetEndAtomIdx()])))
    avg_bl = float(np.median(blens)) if blens else 1.5

    labels = [_atom_label(mol.GetAtomWithIdx(i)) for i in range(n_atoms)]
    ring_centers = _build_ring_centroids(mol, coords)

    xmin, ymin = coords.min(axis=0)
    xmax, ymax = coords.max(axis=0)
    span = max(xmax - xmin, ymax - ymin, 2.5 * avg_bl)

    # Adaptive font size & line width based on molecule size
    scale_factor = max(0.65, min(1.15, 11.5 / (span / avg_bl + 2.0)))
    lw_main = 1.9 * scale_factor
    lw_inner = 1.55 * scale_factor
    font_sz = 11.5 * scale_factor

    trim_dist = 0.28 * avg_bl
    dbl_ring_off = 0.17 * avg_bl
    dbl_sym_off = 0.085 * avg_bl
    trp_off = 0.14 * avg_bl

    def _plot_seg(a: np.ndarray, b: np.ndarray, lw: float, color: str = "#1A1A1A", ls: str = "-"):
        ax.plot(
            [a[0], b[0]],
            [a[1], b[1]],
            color=color,
            lw=lw,
            ls=ls,
            solid_capstyle="round",
            solid_joinstyle="round",
            zorder=2,
        )

    for bond in mol.GetBonds():
        u, v = bond.GetBeginAtomIdx(), bond.GetEndAtomIdx()
        p1, p2 = coords[u], coords[v]
        dv = p2 - p1
        length = float(np.linalg.norm(dv))
        if length < 1e-6:
            continue
        t1 = trim_dist if labels[u] else 0.0
        t2 = trim_dist if labels[v] else 0.0
        q1, q2 = _trim_segment(p1, p2, t1, t2)

        perp = np.array([-dv[1], dv[0]]) / length
        bt = bond.GetBondType()
        bkey = (u, v) if u < v else (v, u)

        if bt == Chem.BondType.DOUBLE:
            if bkey in ring_centers:
                # ChemDraw style: outer bond exact, inner bond shifted toward ring centroid & shortened!
                mid = 0.5 * (p1 + p2)
                to_center = ring_centers[bkey] - mid
                if float(np.dot(perp, to_center)) < 0:
                    perp = -perp
                _plot_seg(q1, q2, lw=lw_main)
                in1, in2 = _trim_segment(p1 + perp * dbl_ring_off, p2 + perp * dbl_ring_off, max(t1, 0.16 * avg_bl), max(t2, 0.16 * avg_bl))
                _plot_seg(in1, in2, lw=lw_inner)
            else:
                # Acyclic double bond (e.g. C=O, C=C): clean symmetric parallel lines
                _plot_seg(q1 + perp * dbl_sym_off, q2 + perp * dbl_sym_off, lw=lw_inner)
                _plot_seg(q1 - perp * dbl_sym_off, q2 - perp * dbl_sym_off, lw=lw_inner)
        elif bt == Chem.BondType.TRIPLE:
            _plot_seg(q1, q2, lw=lw_main)
            t_in1, t_in2 = _trim_segment(p1, p2, max(t1, 0.10 * avg_bl), max(t2, 0.10 * avg_bl))
            _plot_seg(t_in1 + perp * trp_off, t_in2 + perp * trp_off, lw=lw_inner * 0.9)
            _plot_seg(t_in1 - perp * trp_off, t_in2 - perp * trp_off, lw=lw_inner * 0.9)
        elif bt == Chem.BondType.AROMATIC:
            _plot_seg(q1, q2, lw=lw_main)
            if bkey in ring_centers:
                mid = 0.5 * (p1 + p2)
                if float(np.dot(perp, ring_centers[bkey] - mid)) < 0:
                    perp = -perp
            in1, in2 = _trim_segment(p1 + perp * dbl_ring_off, p2 + perp * dbl_ring_off, max(t1, 0.16 * avg_bl), max(t2, 0.16 * avg_bl))
            _plot_seg(in1, in2, lw=lw_inner * 0.85, ls="--")
        else:
            _plot_seg(q1, q2, lw=lw_main)

    # Draw crisp heteroatom labels (no heavy boxes!)
    for i in range(n_atoms):
        lbl = labels[i]
        if not lbl:
            continue
        col = ATOM_COLORS.get(mol.GetAtomWithIdx(i).GetSymbol(), "#1A1A1A")
        ax.text(
            coords[i, 0],
            coords[i, 1],
            lbl,
            color=col,
            fontsize=font_sz,
            fontweight="bold",
            family="sans-serif",
            ha="center",
            va="center",
            zorder=4,
        )

    pad = 0.85 * avg_bl
    cx, cy = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax)
    half = 0.5 * span + pad
    ax.set_xlim(cx - half, cx + half)
    ax.set_ylim(cy - half, cy + half)
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_edgecolor("#E0E4EA")
        sp.set_linewidth(1.0)
    ax.set_facecolor("#FFFFFF")
    ax.set_title(title, fontsize=10.5, pad=8, fontweight="bold", color="#1F2937")


def main():
    parser = argparse.ArgumentParser(description="Publication-grade headless 2D structure renderer (no libXrender)")
    parser.add_argument("--json", type=str, required=True, help="Path to *_prediction_result.json")
    parser.add_argument("--out-dir", type=str, default="", help="Output directory (default: <json_stem>_2d)")
    parser.add_argument("--top-k", type=int, default=10, help="Number of top candidates to render")
    parser.add_argument("--cols", type=int, default=5, help="Columns per row in grid image")
    parser.add_argument("--dpi", type=int, default=220, help="PNG resolution (DPI)")
    args = parser.parse_args()

    json_path = Path(args.json)
    data = json.loads(json_path.read_text(encoding="utf-8"))
    items = data.get("top_k", [])[: args.top_k]
    if not items:
        raise ValueError(f"No 'top_k' predictions found in {json_path}")

    out_dir = Path(args.out_dir) if args.out_dir else json_path.parent / f"{json_path.stem}_2d"
    out_dir.mkdir(parents=True, exist_ok=True)

    mols, titles = [], []
    for it in items:
        mol = Chem.MolFromSmiles(it["smiles"])
        if mol is None:
            continue
        mol_draw = Chem.Mol(mol)
        try:
            Chem.Kekulize(mol_draw, clearAromaticFlags=True)
        except Exception:
            mol_draw = Chem.Mol(mol)
        AllChem.Compute2DCoords(mol_draw)

        rk = it.get("rank", len(mols) + 1)
        sc = float(it.get("srmgt_score", 0.0))
        form = it.get("formula", "")
        mw = float(it.get("exact_mw", 0.0))
        ik = it.get("inchikey", "")
        mol_draw.SetProp("_Name", f"Rank{rk}_{form}_SRMGT_{sc:.4f}")
        mol_draw.SetProp("Rank", str(rk))
        mol_draw.SetProp("SRMGT_Score", f"{sc:.4f}")
        mol_draw.SetProp("Formula", form)
        mol_draw.SetProp("ExactMW", f"{mw:.4f}")
        mol_draw.SetProp("InChIKey", ik)
        mol_draw.SetProp("SMILES", it["smiles"])
        mols.append(mol_draw)
        titles.append(f"#{rk}  SR-MGT={sc:.4f}\n{form}  (MW {mw:.2f})")

    if not mols:
        raise ValueError("No valid SMILES could be parsed by RDKit.")

    n = len(mols)
    cols = min(args.cols, n)
    rows = int(math.ceil(n / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4.6 * cols, 4.8 * rows), facecolor="#F8FAFC")
    axes_flat = np.atleast_1d(axes).ravel()

    for i, ax in enumerate(axes_flat):
        if i < n:
            draw_mol_on_ax(ax, mols[i], titles[i])
        else:
            ax.axis("off")

    fig.tight_layout(pad=1.4)
    png_path = out_dir / f"{json_path.stem}_top{n}.png"
    svg_path = out_dir / f"{json_path.stem}_top{n}.svg"
    fig.savefig(png_path, dpi=args.dpi, facecolor="#F8FAFC")
    fig.savefig(svg_path, facecolor="#F8FAFC")
    plt.close(fig)
    print(f"Saved PNG grid : {png_path}")
    print(f"Saved SVG grid : {svg_path}")

    sdf_path = out_dir / f"{json_path.stem}_top{n}.sdf"
    writer = Chem.SDWriter(str(sdf_path))
    for mol in mols:
        writer.write(mol)
    writer.close()
    print(f"Saved 2D SDF   : {sdf_path}")


if __name__ == "__main__":
    main()
