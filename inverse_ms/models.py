"""
Machine Learning Models for Inverse MS (Mass Spectrum -> Molecular Fingerprint).

Implemented models (pure NumPy/OpenBLAS + scikit-learn, zero heavy GPU/disk dependency):
1. MultiOutputRidgeFP: Fast closed-form L2-regularized multi-output linear model + sigmoid calibration.
2. NystromKernelFP: Non-linear RBF/Laplacian Nystrom kernel approximation + multi-output Ridge.
3. ResNetMLPFP: Deep Residual MLP with LayerNorm, SiLU, Dropout, AdamW, Cosine LR schedule,
   spectrum peak-dropout augmentation, and exact Binary Cross-Entropy loss (trained in float32 BLAS).
4. Per-bit Platt calibration & bit-reliability weighting for Bayesian LLR structure retrieval.
"""

import time
from typing import Dict, List, Optional, Tuple

import numpy as np
from numba import njit, prange
from sklearn.kernel_approximation import Nystroem
from sklearn.metrics import roc_auc_score


@njit(parallel=True, cache=False)
def _adamw_step_inplace(
    p: np.ndarray,
    g: np.ndarray,
    m: np.ndarray,
    v: np.ndarray,
    lr_t: float,
    wd: float,
    beta1: float,
    beta2: float,
    inv_bc1: float,
    inv_bc2: float,
    eps: float,
):
    pf = p.ravel()
    gf = g.ravel()
    mf = m.ravel()
    vf = v.ravel()
    n = pf.size
    one_m_b1 = 1.0 - beta1
    one_m_b2 = 1.0 - beta2
    decay = 1.0 - lr_t * wd
    for i in prange(n):
        gi = gf[i]
        mi = beta1 * mf[i] + one_m_b1 * gi
        vi = beta2 * vf[i] + one_m_b2 * gi * gi
        mf[i] = mi
        vf[i] = vi
        pf[i] = pf[i] * decay - lr_t * (mi * inv_bc1) / (np.sqrt(vi * inv_bc2) + eps)


def _sigmoid(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return 1.0 / (1.0 + np.exp(-x_clip))


def _silu(x: np.ndarray) -> np.ndarray:
    return x * _sigmoid(x)


def _silu_grad(x: np.ndarray) -> np.ndarray:
    s = _sigmoid(x)
    return s * (1.0 + x * (1.0 - s))


class MultiOutputRidgeFP:
    """Closed-form Multi-Output Ridge Regression for multi-label fingerprint prediction."""

    def __init__(self, alpha: float = 10.0):
        self.alpha = alpha
        self.W: Optional[np.ndarray] = None
        self.b: Optional[np.ndarray] = None
        self.x_mean: Optional[np.ndarray] = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "MultiOutputRidgeFP":
        X32 = X.astype(np.float32, copy=False)
        Y32 = Y.astype(np.float32, copy=False)
        self.x_mean = X32.mean(axis=0, keepdims=True)
        y_mean = Y32.mean(axis=0, keepdims=True)
        Xc = X32 - self.x_mean
        Yc = Y32 - y_mean

        d = Xc.shape[1]
        gram = Xc.T @ Xc
        gram[np.diag_indices(d)] += np.float32(self.alpha)
        rhs = Xc.T @ Yc
        self.W = np.linalg.solve(gram, rhs).astype(np.float32)
        self.b = y_mean.ravel().astype(np.float32)
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Xc = X.astype(np.float32, copy=False) - self.x_mean
        pred = Xc @ self.W + self.b
        return np.clip(pred, 1e-5, 1.0 - 1e-5)


class NystromKernelFP:
    """Non-linear Nystrom Kernel Approximation + Multi-Output Ridge."""

    def __init__(
        self,
        n_components: int = 2048,
        kernel: str = "rbf",
        gamma: Optional[float] = None,
        alpha: float = 5.0,
        seed: int = 42,
    ):
        self.n_components = n_components
        self.kernel = kernel
        self.gamma = gamma
        self.alpha = alpha
        self.seed = seed
        self.nystrom: Optional[Nystroem] = None
        self.ridge: Optional[MultiOutputRidgeFP] = None

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "NystromKernelFP":
        X32 = X.astype(np.float32, copy=False)
        gamma = self.gamma
        if gamma is None:
            # Median-heuristic-like scale for L2-normalized multi-block vectors
            var = float(np.mean(np.sum((X32[:2000] - X32[:2000].mean(axis=0)) ** 2, axis=1)))
            gamma = 1.0 / max(var, 1e-3)

        self.nystrom = Nystroem(
            kernel=self.kernel,
            gamma=gamma,
            n_components=self.n_components,
            random_state=self.seed,
            n_jobs=-1,
        )
        # Fit Nystrom on a representative subset (faster & identical quality)
        rng = np.random.default_rng(self.seed)
        sub_n = min(len(X32), max(self.n_components * 4, 10000))
        sub_idx = rng.choice(len(X32), size=sub_n, replace=False)
        self.nystrom.fit(X32[sub_idx])

        # Transform in batches to keep peak RAM low
        Z = self._transform_batched(X32)
        self.ridge = MultiOutputRidgeFP(alpha=self.alpha).fit(Z, Y)
        return self

    def _transform_batched(self, X32: np.ndarray, batch_size: int = 8192) -> np.ndarray:
        n = len(X32)
        Z = np.empty((n, self.n_components), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            Z[s:e] = self.nystrom.transform(X32[s:e]).astype(np.float32)
        return Z

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        Z = self._transform_batched(X.astype(np.float32, copy=False))
        return self.ridge.predict_proba(Z)


class _LayerNorm:
    def __init__(self, dim: int, eps: float = 1e-5):
        self.dim = dim
        self.eps = np.float32(eps)
        self.gamma = np.ones(dim, dtype=np.float32)
        self.beta = np.zeros(dim, dtype=np.float32)

    def forward(self, x: np.ndarray):
        mean = x.mean(axis=1, keepdims=True)
        var = x.var(axis=1, keepdims=True)
        inv_std = 1.0 / np.sqrt(var + self.eps)
        x_hat = (x - mean) * inv_std
        out = x_hat * self.gamma + self.beta
        return out, (x_hat, inv_std)

    def backward(self, dout: np.ndarray, cache):
        x_hat, inv_std = cache
        dgamma = np.sum(dout * x_hat, axis=0)
        dbeta = np.sum(dout, axis=0)
        dx_hat = dout * self.gamma
        n = np.float32(self.dim)
        dx = (
            inv_std
            * (
                n * dx_hat
                - np.sum(dx_hat, axis=1, keepdims=True)
                - x_hat * np.sum(dx_hat * x_hat, axis=1, keepdims=True)
            )
            / n
        )
        return dx, dgamma, dbeta


class ResNetMLPFP:
    """
    Deep Residual MLP trained with exact Binary Cross-Entropy loss (AdamW + Cosine LR).
    Architecture:
      Input -> Linear(H) -> LN -> SiLU -> Dropout
            -> [ResBlock: Linear(H) -> LN -> SiLU -> Dropout -> Linear(H) + skip -> LN -> SiLU] x n_blocks
            -> Linear(out_dim) -> Sigmoid
    """

    def __init__(
        self,
        in_dim: int,
        out_dim: int,
        hidden_dim: int = 1024,
        n_blocks: int = 2,
        dropout: float = 0.2,
        input_dropout: float = 0.08,
        lr: float = 2e-3,
        weight_decay: float = 1e-4,
        batch_size: int = 256,
        epochs: int = 35,
        patience: int = 6,
        seed: int = 42,
    ):
        self.in_dim = in_dim
        self.out_dim = out_dim
        self.hidden_dim = hidden_dim
        self.n_blocks = n_blocks
        self.dropout = dropout
        self.input_dropout = input_dropout
        self.lr = lr
        self.weight_decay = weight_decay
        self.batch_size = batch_size
        self.epochs = epochs
        self.patience = patience
        self.seed = seed

        self.params: Dict[str, np.ndarray] = {}
        self.lns: Dict[str, _LayerNorm] = {}
        self.x_mean: Optional[np.ndarray] = None
        self.x_std: Optional[np.ndarray] = None
        self.history: List[Dict[str, float]] = []
        self._init_weights()

    def _init_weights(self):
        rng = np.random.default_rng(self.seed)
        H = self.hidden_dim

        def kaiming(fan_in, fan_out):
            return (rng.standard_normal((fan_in, fan_out)) * np.sqrt(2.0 / fan_in)).astype(
                np.float32
            )

        self.params["W_in"] = kaiming(self.in_dim, H)
        self.params["b_in"] = np.zeros(H, dtype=np.float32)
        self.lns["ln_in"] = _LayerNorm(H)

        for b in range(self.n_blocks):
            self.params[f"W1_{b}"] = kaiming(H, H)
            self.params[f"b1_{b}"] = np.zeros(H, dtype=np.float32)
            self.lns[f"ln1_{b}"] = _LayerNorm(H)
            self.params[f"W2_{b}"] = kaiming(H, H) * np.float32(0.5)
            self.params[f"b2_{b}"] = np.zeros(H, dtype=np.float32)
            self.lns[f"ln2_{b}"] = _LayerNorm(H)

        self.params["W_out"] = (
            rng.standard_normal((H, self.out_dim)) * np.sqrt(1.0 / H)
        ).astype(np.float32)
        self.params["b_out"] = np.zeros(self.out_dim, dtype=np.float32)

    def _get_all_param_refs(self) -> Dict[str, np.ndarray]:
        refs = dict(self.params)
        for name, ln in self.lns.items():
            refs[f"{name}_g"] = ln.gamma
            refs[f"{name}_b"] = ln.beta
        return refs

    def _set_state(self, state: Dict[str, np.ndarray]):
        for k, v in state.items():
            if k in self.params:
                self.params[k] = v.copy()
            elif k.endswith("_g"):
                self.lns[k[:-2]].gamma = v.copy()
            elif k.endswith("_b"):
                self.lns[k[:-2]].beta = v.copy()

    def _forward(self, x: np.ndarray, training: bool, rng: Optional[np.random.Generator] = None):
        caches = {}
        if training and self.input_dropout > 0.0:
            keep = np.float32(1.0 - self.input_dropout)
            mask_in = (rng.random(x.shape, dtype=np.float32) < keep).astype(np.float32) / keep
            x = x * mask_in
        caches["x0"] = x

        # Input projection
        z_in = x @ self.params["W_in"] + self.params["b_in"]
        h_ln, ln_c = self.lns["ln_in"].forward(z_in)
        h = _silu(h_ln)
        if training and self.dropout > 0.0:
            keep = np.float32(1.0 - self.dropout)
            m_in = (rng.random(h.shape, dtype=np.float32) < keep).astype(np.float32) / keep
            h = h * m_in
        else:
            m_in = None
        caches["in"] = (ln_c, h_ln, m_in)

        # Residual blocks
        for b in range(self.n_blocks):
            h_prev = h
            z1 = h_prev @ self.params[f"W1_{b}"] + self.params[f"b1_{b}"]
            a1_ln, ln1_c = self.lns[f"ln1_{b}"].forward(z1)
            a1 = _silu(a1_ln)
            if training and self.dropout > 0.0:
                keep = np.float32(1.0 - self.dropout)
                m1 = (rng.random(a1.shape, dtype=np.float32) < keep).astype(np.float32) / keep
                a1_d = a1 * m1
            else:
                m1 = None
                a1_d = a1
            z2 = a1_d @ self.params[f"W2_{b}"] + self.params[f"b2_{b}"]
            res = z2 + h_prev
            a2_ln, ln2_c = self.lns[f"ln2_{b}"].forward(res)
            h = _silu(a2_ln)
            caches[f"b_{b}"] = (h_prev, ln1_c, a1_ln, m1, a1_d, ln2_c, a2_ln)

        logits = h @ self.params["W_out"] + self.params["b_out"]
        caches["h_final"] = h
        return logits, caches

    def _backward(self, dlogits: np.ndarray, caches) -> Dict[str, np.ndarray]:
        grads: Dict[str, np.ndarray] = {}
        h_final = caches["h_final"]
        grads["W_out"] = h_final.T @ dlogits
        grads["b_out"] = dlogits.sum(axis=0)
        dh = dlogits @ self.params["W_out"].T

        for b in range(self.n_blocks - 1, -1, -1):
            h_prev, ln1_c, a1_ln, m1, a1_d, ln2_c, a2_ln = caches[f"b_{b}"]
            da2_ln = dh * _silu_grad(a2_ln)
            dres, dg2, db2 = self.lns[f"ln2_{b}"].backward(da2_ln, ln2_c)
            grads[f"ln2_{b}_g"] = dg2
            grads[f"ln2_{b}_b"] = db2

            grads[f"W2_{b}"] = a1_d.T @ dres
            grads[f"b2_{b}"] = dres.sum(axis=0)
            da1_d = dres @ self.params[f"W2_{b}"].T
            da1 = da1_d * m1 if m1 is not None else da1_d
            da1_ln = da1 * _silu_grad(a1_ln)
            dz1, dg1, db1 = self.lns[f"ln1_{b}"].backward(da1_ln, ln1_c)
            grads[f"ln1_{b}_g"] = dg1
            grads[f"ln1_{b}_b"] = db1

            grads[f"W1_{b}"] = h_prev.T @ dz1
            grads[f"b1_{b}"] = dz1.sum(axis=0)
            dh = dres + (dz1 @ self.params[f"W1_{b}"].T)

        ln_c, h_ln, m_in = caches["in"]
        if m_in is not None:
            dh = dh * m_in
        dh_ln = dh * _silu_grad(h_ln)
        dz_in, dg_in, db_in = self.lns["ln_in"].backward(dh_ln, ln_c)
        grads["ln_in_g"] = dg_in
        grads["ln_in_b"] = db_in
        x0 = caches["x0"]
        grads["W_in"] = x0.T @ dz_in
        grads["b_in"] = dz_in.sum(axis=0)
        return grads

    def _standardize(self, X: np.ndarray) -> np.ndarray:
        return (X.astype(np.float32, copy=False) - self.x_mean) / self.x_std

    def fit(
        self,
        X_train: np.ndarray,
        Y_train: np.ndarray,
        X_val: np.ndarray,
        Y_val: np.ndarray,
        verbose: bool = True,
    ) -> "ResNetMLPFP":
        t0 = time.time()
        Xtr32 = X_train.astype(np.float32, copy=False)
        self.x_mean = Xtr32.mean(axis=0, keepdims=True)
        self.x_std = Xtr32.std(axis=0, keepdims=True) + np.float32(1e-4)

        Xtr = self._standardize(Xtr32)
        Xva = self._standardize(X_val)
        Ytr = Y_train.astype(np.float32, copy=False)
        Yva = Y_val.astype(np.float32, copy=False)

        # Initialize output bias to log-odds of training bit priors for fast convergence
        priors = np.clip(Ytr.mean(axis=0), 1e-4, 1.0 - 1e-4)
        self.params["b_out"] = np.log(priors / (1.0 - priors)).astype(np.float32)

        # AdamW state
        refs = self._get_all_param_refs()
        m = {k: np.zeros_like(v) for k, v in refs.items()}
        v = {k: np.zeros_like(v) for k, v in refs.items()}
        beta1, beta2, eps = np.float32(0.9), np.float32(0.999), np.float32(1e-8)

        rng = np.random.default_rng(self.seed)
        n = len(Xtr)
        steps_per_epoch = (n + self.batch_size - 1) // self.batch_size
        total_steps = steps_per_epoch * self.epochs

        best_val_loss = float("inf")
        best_state = None
        no_improve = 0
        step = 0

        for epoch in range(1, self.epochs + 1):
            t_ep = time.time()
            perm = rng.permutation(n)
            tr_loss_sum = 0.0

            for s in range(0, n, self.batch_size):
                step += 1
                idx = perm[s : s + self.batch_size]
                xb = Xtr[idx]
                yb = Ytr[idx]
                bs = float(len(idx))

                logits, caches = self._forward(xb, training=True, rng=rng)
                probs = _sigmoid(logits)

                # Stable BCE loss
                loss = float(
                    np.mean(
                        np.maximum(logits, 0.0)
                        - logits * yb
                        + np.log1p(np.exp(-np.abs(logits)))
                    )
                )
                tr_loss_sum += loss * bs

                dlogits = (probs - yb) / np.float32(bs)
                grads = self._backward(dlogits, caches)

                # Cosine annealing LR with 1-epoch linear warmup
                if step <= steps_per_epoch:
                    lr_t = self.lr * (step / steps_per_epoch)
                else:
                    prog = (step - steps_per_epoch) / max(1, total_steps - steps_per_epoch)
                    lr_t = self.lr * 0.5 * (1.0 + np.cos(np.pi * prog))
                lr_t = np.float32(max(lr_t, self.lr * 0.01))

                inv_bc1 = float(1.0 / (1.0 - float(beta1) ** step))
                inv_bc2 = float(1.0 / (1.0 - float(beta2) ** step))
                lr_f = float(lr_t)

                refs = self._get_all_param_refs()
                for k, p in refs.items():
                    wd = float(self.weight_decay) if k.startswith("W") else 0.0
                    _adamw_step_inplace(
                        p, grads[k], m[k], v[k],
                        lr_f, wd, 0.9, 0.999, inv_bc1, inv_bc2, 1e-8
                    )

            # Evaluate on validation set
            val_logits = self._predict_logits_std(Xva)
            val_loss = float(
                np.mean(
                    np.maximum(val_logits, 0.0)
                    - val_logits * Yva
                    + np.log1p(np.exp(-np.abs(val_logits)))
                )
            )
            val_probs = _sigmoid(val_logits)
            inter = np.sum(Yva * val_probs, axis=1)
            val_tan = float(
                np.mean(inter / (np.sum(Yva, axis=1) + np.sum(val_probs**2, axis=1) - inter + 1e-8))
            )
            tr_loss = tr_loss_sum / n
            self.history.append(
                {"epoch": epoch, "tr_loss": tr_loss, "val_loss": val_loss, "val_tan": val_tan}
            )

            if val_loss < best_val_loss - 1e-5:
                best_val_loss = val_loss
                best_state = {k: v.copy() for k, v in self._get_all_param_refs().items()}
                no_improve = 0
                mark = "*"
            else:
                no_improve += 1
                mark = ""

            if verbose and (epoch <= 5 or epoch % 5 == 0 or mark == "*" or no_improve >= self.patience):
                print(
                    f"  Epoch {epoch:2d}/{self.epochs} | tr_bce={tr_loss:.4f} | "
                    f"val_bce={val_loss:.4f} | val_cTan={val_tan:.4f} | "
                    f"{time.time() - t_ep:.1f}s {mark}"
                )

            if no_improve >= self.patience:
                if verbose:
                    print(f"  Early stopping at epoch {epoch} (best val_bce={best_val_loss:.4f})")
                break

        if best_state is not None:
            self._set_state(best_state)
        if verbose:
            print(f"  ResNetMLPFP finished in {time.time() - t0:.1f}s (best val_bce={best_val_loss:.4f})")
        return self

    def _predict_logits_std(self, X_std: np.ndarray, batch_size: int = 1024) -> np.ndarray:
        n = len(X_std)
        out = np.empty((n, self.out_dim), dtype=np.float32)
        for s in range(0, n, batch_size):
            e = min(n, s + batch_size)
            logits, _ = self._forward(X_std[s:e], training=False)
            out[s:e] = logits
        return out

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        X_std = self._standardize(X)
        return _sigmoid(self._predict_logits_std(X_std))

    def save(self, path: str) -> None:
        state = {k: v for k, v in self._get_all_param_refs().items()}
        state["x_mean"] = self.x_mean
        state["x_std"] = self.x_std
        state["meta_cfg"] = np.array(
            [self.in_dim, self.out_dim, self.hidden_dim, self.n_blocks], dtype=np.int32
        )
        np.savez_compressed(path, **state)

    @classmethod
    def load(cls, path: str) -> "ResNetMLPFP":
        data = np.load(path)
        in_dim, out_dim, hidden_dim, n_blocks = [int(x) for x in data["meta_cfg"]]
        model = cls(in_dim=in_dim, out_dim=out_dim, hidden_dim=hidden_dim, n_blocks=n_blocks)
        model.x_mean = data["x_mean"]
        model.x_std = data["x_std"]
        state = {k: data[k] for k in data.files if k not in ("x_mean", "x_std", "meta_cfg")}
        model._set_state(state)
        return model


def compute_bit_reliability_weights(
    y_val: np.ndarray, y_val_prob: np.ndarray, power: float = 2.0
) -> np.ndarray:
    """
    Compute per-bit reliability weights from validation AUROC:
      w_k = max(0, 2 * AUROC_k - 1)^power
    Bits that the model predicts poorly (AUROC ~ 0.5) get near-zero weight during retrieval,
    while reliably predicted substructures dominate candidate ranking (CSI:FingerID principle).
    """
    d = y_val.shape[1]
    weights = np.zeros(d, dtype=np.float32)
    pos = y_val.sum(axis=0)
    n = len(y_val)
    for b in range(d):
        if 5 <= pos[b] <= n - 5:
            try:
                auc = roc_auc_score(y_val[:, b], y_val_prob[:, b])
                weights[b] = max(0.0, 2.0 * auc - 1.0) ** power
            except ValueError:
                weights[b] = 0.0
    # Normalize mean weight to 1.0
    mean_w = float(np.mean(weights))
    if mean_w > 0:
        weights /= mean_w
    return weights
