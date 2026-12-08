"""
Mass Spectrum Feature Engineering for Inverse MS (EI-MS -> Structure).

Provides:
- extract_v1_baseline: Standard sqrt-normalized binned spectrum (m/z 1..650).
- extract_v2_domain: Rich EI-MS domain representation (all computed purely from spectrum,
  no MW leakage):
    1. Sqrt-intensity binned spectrum (m/z 1..650)
    2. Log-intensity + Stein-Scott mass-weighted spectrum (m/z 1..650)
    3. Apparent-M+ Neutral Loss spectrum (delta m/z 1..300 from top significant peak)
    4. Pairwise Peak-to-Peak Mass Difference spectrum (delta m/z 1..200 among top-25 peaks)
    5. EI-MS physicochemical & statistical descriptors (~58 dims):
       - Apparent M+, base peak, mass range, centroid, std, peak counts, entropy
       - Nitrogen rule parity features (even/odd intensity ratios at high m/z)
       - Isotope ratio patterns (+1, +2, +4 ratios at apparent M+ and top peaks -> C, Cl, Br, S, Si)
       - Homologous ion series (m/z mod 14 intensity & count histograms)
       - Diagnostic EI-MS fragment ions (acylium, alkyl, aromatic, oxonium, iminium, TMS, etc.)
"""

import numpy as np
from numba import njit, prange


@njit(parallel=True, cache=False)
def extract_v1_baseline(
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    max_mz: int = 650,
) -> np.ndarray:
    """Baseline feature: sqrt-scaled L2-normalized binned spectrum (N, max_mz)."""
    n = len(indptr) - 1
    X = np.zeros((n, max_mz), dtype=np.float32)

    for i in prange(n):
        s = indptr[i]
        e = indptr[i + 1]
        if s >= e:
            continue
        max_int = 0.0
        for k in range(s, e):
            v = float(intensity[k])
            if v > max_int:
                max_int = v
        if max_int <= 0.0:
            continue
        norm2 = 0.0
        for k in range(s, e):
            m = int(mz[k])
            if 1 <= m <= max_mz:
                val = np.sqrt(float(intensity[k]) / max_int)
                X[i, m - 1] = val
                norm2 += val * val
        if norm2 > 0.0:
            inv = 1.0 / np.sqrt(norm2)
            for j in range(max_mz):
                X[i, j] *= inv
    return X


@njit(parallel=True, cache=False)
def extract_v2_domain(
    indptr: np.ndarray,
    mz: np.ndarray,
    intensity: np.ndarray,
    max_mz: int = 650,
    max_nl: int = 300,
    max_diff: int = 200,
) -> np.ndarray:
    """
    Rich EI-MS domain feature vector (purely from spectrum peaks, zero MW leakage).
    Total dims = max_mz (sqrt) + max_mz (log*mz^0.5) + max_nl (neutral loss)
                 + max_diff (pairwise peak diff) + 64 (domain stats/isotopes/mod14/diagnostic)
               = 650 + 650 + 300 + 200 + 64 = 1864 dims.
    """
    n = len(indptr) - 1
    n_stats = 64
    off_log = max_mz
    off_nl = 2 * max_mz
    off_diff = off_nl + max_nl
    off_stat = off_diff + max_diff
    total_dim = off_stat + n_stats

    X = np.zeros((n, total_dim), dtype=np.float32)

    # Diagnostic EI-MS ions (20 well-known fragment m/z values)
    diag_ions = np.array(
        [15, 29, 30, 31, 41, 43, 44, 45, 55, 57, 58, 59, 69, 71, 73, 77, 91, 105, 119, 147],
        dtype=np.int32,
    )

    for i in prange(n):
        s = indptr[i]
        e = indptr[i + 1]
        if s >= e:
            continue

        # 1. Find max intensity, base peak, apparent M+ (highest m/z with rel_int >= 0.5%)
        max_int = 0.0
        base_mz = 0
        for k in range(s, e):
            v = float(intensity[k])
            if v > max_int:
                max_int = v
                base_mz = int(mz[k])
        if max_int <= 0.0:
            continue

        app_m_plus = 0
        max_mz_any = 0
        for k in range(s, e):
            m = int(mz[k])
            rel = float(intensity[k]) / max_int
            if m > max_mz_any:
                max_mz_any = m
            if rel >= 0.005 and m > app_m_plus:
                app_m_plus = m
        if app_m_plus == 0:
            app_m_plus = max_mz_any

        # 2. Fill sqrt spectrum & log*mass-weighted spectrum + gather stats
        norm_sqrt = 0.0
        norm_log = 0.0
        sum_rel = 0.0
        sum_mz_w = 0.0
        sum_mz2_w = 0.0
        n_sig_1 = 0
        n_sig_5 = 0
        n_sig_20 = 0
        even_int = 0.0
        odd_int = 0.0
        high_even_int = 0.0
        high_odd_int = 0.0
        high_thresh = int(app_m_plus * 0.6)

        mod14_int = np.zeros(14, dtype=np.float32)

        for k in range(s, e):
            m = int(mz[k])
            rel = float(intensity[k]) / max_int
            sum_rel += rel
            sum_mz_w += m * rel
            sum_mz2_w += (m * m) * rel
            if rel >= 0.01:
                n_sig_1 += 1
            if rel >= 0.05:
                n_sig_5 += 1
            if rel >= 0.20:
                n_sig_20 += 1
            if (m & 1) == 0:
                even_int += rel
                if m >= high_thresh:
                    high_even_int += rel
            else:
                odd_int += rel
                if m >= high_thresh:
                    high_odd_int += rel
            mod14_int[m % 14] += np.sqrt(rel)

            if 1 <= m <= max_mz:
                v_sq = np.sqrt(rel)
                X[i, m - 1] = v_sq
                norm_sqrt += v_sq * v_sq

                # Stein-Scott inspired log + mass weighting
                v_lg = np.log1p(100.0 * rel) * np.sqrt(float(m) / 100.0)
                X[i, off_log + m - 1] = v_lg
                norm_log += v_lg * v_lg

            # Neutral loss from apparent M+
            nl = app_m_plus - m
            if 1 <= nl <= max_nl:
                v_nl = np.sqrt(rel)
                if v_nl > X[i, off_nl + nl - 1]:
                    X[i, off_nl + nl - 1] = v_nl

        if norm_sqrt > 0.0:
            inv = 1.0 / np.sqrt(norm_sqrt)
            for j in range(max_mz):
                X[i, j] *= inv
        if norm_log > 0.0:
            inv = 1.0 / np.sqrt(norm_log)
            for j in range(max_mz):
                X[i, off_log + j] *= inv

        # Normalize neutral loss block
        norm_nl = 0.0
        for j in range(max_nl):
            v = X[i, off_nl + j]
            norm_nl += v * v
        if norm_nl > 0.0:
            inv = 1.0 / np.sqrt(norm_nl)
            for j in range(max_nl):
                X[i, off_nl + j] *= inv

        # 3. Pairwise Peak-to-Peak Mass Differences among top-25 peaks
        top_k = 25
        top_mz = np.zeros(top_k, dtype=np.int32)
        top_rel = np.zeros(top_k, dtype=np.float32)
        n_top = 0
        for k in range(s, e):
            rel = float(intensity[k]) / max_int
            m = int(mz[k])
            if n_top < top_k:
                top_mz[n_top] = m
                top_rel[n_top] = rel
                n_top += 1
            else:
                # Replace smallest if larger
                min_idx = 0
                min_val = top_rel[0]
                for t in range(1, top_k):
                    if top_rel[t] < min_val:
                        min_val = top_rel[t]
                        min_idx = t
                if rel > min_val:
                    top_mz[min_idx] = m
                    top_rel[min_idx] = rel

        for a in range(n_top):
            for b in range(a + 1, n_top):
                dm = top_mz[a] - top_mz[b]
                if dm < 0:
                    dm = -dm
                if 1 <= dm <= max_diff:
                    X[i, off_diff + dm - 1] += np.sqrt(top_rel[a] * top_rel[b])

        norm_diff = 0.0
        for j in range(max_diff):
            v = X[i, off_diff + j]
            norm_diff += v * v
        if norm_diff > 0.0:
            inv = 1.0 / np.sqrt(norm_diff)
            for j in range(max_diff):
                X[i, off_diff + j] *= inv

        # 4. Isotope ratios around apparent M+ and top-5 peaks (Cl/Br/S/C signals)
        # Helper lookup via linear scan (spectra are small, ~50 peaks)
        # First compute intensity at app_m_plus and its +1, +2, +4, -1, -2 neighbors
        int_m0 = 0.0
        int_p1 = 0.0
        int_p2 = 0.0
        int_p4 = 0.0
        int_m1 = 0.0
        int_m2 = 0.0
        for k in range(s, e):
            m = int(mz[k])
            rel = float(intensity[k]) / max_int
            if m == app_m_plus:
                int_m0 = rel
            elif m == app_m_plus + 1:
                int_p1 = rel
            elif m == app_m_plus + 2:
                int_p2 = rel
            elif m == app_m_plus + 4:
                int_p4 = rel
            elif m == app_m_plus - 1:
                int_m1 = rel
            elif m == app_m_plus - 2:
                int_m2 = rel

        # Also check max +2/+0 isotope ratio among top-10 peaks (for Cl/Br fragments)
        max_iso_p2 = 0.0
        mean_iso_p1 = 0.0
        iso_cnt = 0
        for a in range(min(n_top, 10)):
            if top_rel[a] < 0.05:
                continue
            tm = top_mz[a]
            tp1 = 0.0
            tp2 = 0.0
            for k in range(s, e):
                m = int(mz[k])
                if m == tm + 1:
                    tp1 = float(intensity[k]) / max_int
                elif m == tm + 2:
                    tp2 = float(intensity[k]) / max_int
            r1 = min(tp1 / (top_rel[a] + 1e-6), 2.0)
            r2 = min(tp2 / (top_rel[a] + 1e-6), 2.0)
            mean_iso_p1 += r1
            iso_cnt += 1
            if r2 > max_iso_p2:
                max_iso_p2 = r2
        if iso_cnt > 0:
            mean_iso_p1 /= iso_cnt

        # Entropy of intensity distribution
        entropy = 0.0
        if sum_rel > 0.0:
            for k in range(s, e):
                p = (float(intensity[k]) / max_int) / sum_rel
                if p > 1e-9:
                    entropy -= p * np.log(p)

        centroid = sum_mz_w / (sum_rel + 1e-6)
        var_mz = max(0.0, sum_mz2_w / (sum_rel + 1e-6) - centroid * centroid)
        std_mz = np.sqrt(var_mz)

        # Fill 64 domain descriptors
        st = off_stat
        X[i, st + 0] = float(app_m_plus) / 500.0
        X[i, st + 1] = float(max_mz_any) / 500.0
        X[i, st + 2] = float(base_mz) / 500.0
        X[i, st + 3] = float(app_m_plus - base_mz) / 500.0
        X[i, st + 4] = float(base_mz) / (float(app_m_plus) + 1.0)
        X[i, st + 5] = centroid / 500.0
        X[i, st + 6] = std_mz / 200.0
        X[i, st + 7] = float(e - s) / 100.0
        X[i, st + 8] = float(n_sig_1) / 50.0
        X[i, st + 9] = float(n_sig_5) / 30.0
        X[i, st + 10] = float(n_sig_20) / 15.0
        X[i, st + 11] = entropy / 5.0
        X[i, st + 12] = np.log1p(sum_rel) / 4.0
        # Nitrogen rule / parity features
        X[i, st + 13] = float(app_m_plus & 1)
        X[i, st + 14] = float(base_mz & 1)
        X[i, st + 15] = even_int / (even_int + odd_int + 1e-6)
        X[i, st + 16] = high_even_int / (high_even_int + high_odd_int + 1e-6)
        # Isotope features
        X[i, st + 17] = np.sqrt(int_m0)
        X[i, st + 18] = min(int_p1 / (int_m0 + 1e-5), 2.0)
        X[i, st + 19] = min(int_p2 / (int_m0 + 1e-5), 2.0)
        X[i, st + 20] = min(int_p4 / (int_m0 + 1e-5), 2.0)
        X[i, st + 21] = min(int_m1 / (int_m0 + 1e-5), 2.0)
        X[i, st + 22] = min(int_m2 / (int_m0 + 1e-5), 2.0)
        X[i, st + 23] = mean_iso_p1
        X[i, st + 24] = max_iso_p2
        # High-mass intensity fraction
        high_frac = (high_even_int + high_odd_int) / (sum_rel + 1e-6)
        X[i, st + 25] = high_frac
        # Mod-14 homologous series (14 dims: st+26 .. st+39)
        mod_sum = 0.0
        for m14 in range(14):
            mod_sum += mod14_int[m14]
        if mod_sum > 0.0:
            for m14 in range(14):
                X[i, st + 26 + m14] = mod14_int[m14] / mod_sum
        # 20 diagnostic ion intensities (st+40 .. st+59)
        for d_idx in range(20):
            dmz = diag_ions[d_idx]
            if 1 <= dmz <= max_mz:
                X[i, st + 40 + d_idx] = X[i, dmz - 1]
        # Top-4 sorted peak m/z ratios (st+60 .. st+63)
        # Simple partial selection for top-4 intensities
        for r in range(min(4, n_top)):
            best = r
            for c in range(r + 1, n_top):
                if top_rel[c] > top_rel[best]:
                    best = c
            # swap
            tm, tr = top_mz[r], top_rel[r]
            top_mz[r], top_rel[r] = top_mz[best], top_rel[best]
            top_mz[best], top_rel[best] = tm, tr
            X[i, st + 60 + r] = float(top_mz[r]) / 500.0

    return X
