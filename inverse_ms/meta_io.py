"""
Zero-Dependency Metadata I/O Helper (`meta.parquet` <-> `meta.pkl.gz`).

Allows the entire NExtIMS v2.0 pipeline to run 100% offline WITHOUT `pyarrow` installed
(using pandas + stdlib gzip/pickle), while remaining 100% compatible with existing
`meta.parquet` caches when `pyarrow` IS available.
"""

from pathlib import Path
from typing import Union

import pandas as pd


def _has_parquet_engine() -> bool:
    for mod in ("pyarrow", "fastparquet"):
        try:
            __import__(mod)
            return True
        except ImportError:
            pass
    return False


def meta_exists(cache_dir: Union[str, Path]) -> bool:
    d = Path(cache_dir)
    if (d / "meta.pkl.gz").exists():
        return True
    if (d / "meta.parquet").exists() and _has_parquet_engine():
        return True
    if (d / "meta.csv.gz").exists():
        return True
    return False


def save_meta(df: pd.DataFrame, cache_dir: Union[str, Path]) -> Path:
    d = Path(cache_dir)
    d.mkdir(parents=True, exist_ok=True)
    # Always write pyarrow-free compressed pickle (fast, preserves exact dtypes, 100% offline)
    pkl_path = d / "meta.pkl.gz"
    df.to_pickle(pkl_path, compression="gzip")
    if _has_parquet_engine():
        df.to_parquet(d / "meta.parquet", index=False, compression="zstd")
        return d / "meta.parquet"
    return pkl_path


def load_meta(cache_dir: Union[str, Path]) -> pd.DataFrame:
    d = Path(cache_dir)
    pq = d / "meta.parquet"
    pkl = d / "meta.pkl.gz"
    csv = d / "meta.csv.gz"
    if pq.exists() and _has_parquet_engine():
        return pd.read_parquet(pq)
    if pkl.exists():
        return pd.read_pickle(pkl)
    if csv.exists():
        return pd.read_csv(csv)
    if pq.exists():
        raise ImportError(
            f"Found {pq} but neither 'pyarrow' nor 'fastparquet' is installed.\n"
            "On an offline PC, either install the bundled wheel: "
            "python -m pip install --no-index --find-links wheels pyarrow\n"
            "or rebuild cache_full from raw NIST17 (which automatically saves meta.pkl.gz without pyarrow)."
        )
    raise FileNotFoundError(f"No meta.parquet / meta.pkl.gz / meta.csv.gz found in {d}")
