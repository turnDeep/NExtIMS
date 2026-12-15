"""Offline experiment: conditional Top-1 replacement. NumPy only. No shipped trained weights."""
from dataclasses import dataclass
import numpy as np

def _unit(x):
    x = np.asarray(x, dtype=np.float64)
    if x.ndim not in (1, 2) or x.shape[-1] != 1000 or not np.isfinite(x).all() or (x < 0).any():
        raise ValueError('Expected nonnegative finite 1..1000 bins')
    mx = x.max(axis=-1, keepdims=True)
    if (mx <= 0).any():
        raise ValueError('Empty spectrum. Filter invalid predictions and record exclusions.')
    return x / mx

def _log(x):
    return np.log1p(x * 100.0)

def views(obs, pred):
    """N x 3 similarities, following 1f527fb. One row per candidate."""
    z = np.vstack([_unit(obs), _unit(pred)])
    out = []
    for a in (z, np.sqrt(z * np.arange(1,1001)), _log(z)):
        u = a / np.linalg.norm(a, axis=1, keepdims=True)
        out.append(u[1:] @ u[0])
    return np.column_stack(out)

def _bin(p):
    # 10 m/z bands x 5 bins of predicted base-peak-normalized intensity.
    return np.arange(1000)//100 * 5 + np.searchsorted([.005, .02, .1, .5], p, side='right')

def _resid(o, p, floor):
    # An unreported peak is censored below a known relative cutoff.
    # With floor=None its intensity is unknown and it is excluded.
    if floor is not None and (not np.isfinite(floor) or not 0 <= floor < 1):
        raise ValueError('floor must be None or a relative intensity in [0,1)')
    observed = o > 0
    d = np.abs(_log(o) - _log(p))
    miss = np.maximum(0, _log(p) - _log(floor)) if floor is not None else 0.
    return np.where(observed, d, miss), observed | (floor is not None)

def fit_error_scale(examples, shrink=100.):
    """Each calibration row = (obs, prediction_for_true_structure, floor).
    Use held-out structures from a development partition disjoint from ranker fitting.
    Use mean v1/v2 intensity as prediction for dual mode, v1 alone for single.
    """
    count = np.zeros(50)
    total = np.zeros(50)
    for obs, prediction, floor in examples:
        o, p = _unit(obs), _unit(prediction)
        if o.ndim != 1 or p.ndim != 1:
            raise ValueError('One pair per calibration row')
        d, use = _resid(o,p,floor)
        b = _bin(p)[use]
        count += np.bincount(b, minlength=50)
        total += np.bincount(b, weights=d[use], minlength=50)
    if count.sum() == 0 or shrink <= 0:
        raise ValueError('Insufficient calibration data or invalid shrinkage')
    mean = total.sum()/count.sum()
    return np.maximum(0.05, (total + shrink * mean) / (count + shrink))

@dataclass
class Pool:
    ids: tuple
    order: np.ndarray
    active: np.ndarray
    features: np.ndarray
    base: np.ndarray
    mode: str

def prepare(ids, formulas, obs, p1, scale, *, p2=None, neural=None, floor=None,
            k=10, same_formula=True, base_scores=None):
    """Compute a small feature table without using the true structure.
    Each row corresponds to one unique candidate in the original input order.
    """
    ids = tuple(ids)
    n = len(ids)
    if not n or len(set(ids)) != n or len(formulas) != n or not all(formulas):
        raise ValueError('Expected unique IDs and a known candidate formula for every row')
    if not isinstance(k, int) or k < 1:
        raise ValueError('k must be a positive integer')
    o, a = _unit(obs), _unit(p1)
    b = _unit(p2) if p2 is not None else a
    scale = np.asarray(scale, dtype=float)
    if a.shape != (n,1000) or a.shape != b.shape or o.shape != (1000,):
        raise ValueError('Expected an observed vector and (n,1000) predictions')
    if scale.shape != (50,) or not np.isfinite(scale).all() or scale.min() <= 0:
        raise ValueError('Invalid residual calibration scale')
    s1 = views(o,a) @ [.35,.35,.30]
    s2 = views(o,b) @ [.35,.35,.30] if p2 is not None else s1
    s = (s1+s2)/2 if base_scores is None else np.asarray(base_scores, dtype=float)
    if s.shape != (n,) or not np.isfinite(s).all() or s.min() < 0:
        raise ValueError('Invalid baseline')
    order = np.argsort(-s, kind='stable')
    lead = order[0]
    # The original winner is always retained. The v1 list can rescue a dual omission.
    eligible = set(order[:k]) | set(np.argsort(-s1,kind='stable')[:k])
    pick = np.array([i for i in order if i in eligible and
                     (not same_formula or formulas[i] == formulas[lead])], dtype=int)
    a, b = a[pick], b[pick]
    p = (a+b)/2
    diff, usable = _resid(o,p,floor)
    err = scale[_bin(p)]
    disagreement = np.abs(_log(a)-_log(b))
    spread = _log(p).var(axis=0)
    # Common reliability weights. No candidate can lower its own loss by inflating its own scale.
    variance = (err**2 + .25*disagreement**2).mean(axis=0)
    w = spread/(spread+variance)
    d = diff / np.sqrt(variance)
    robust = d**2/(1+d**2)
    def quality(mask):
        ww = w * (usable & mask)
        return -(robust @ ww)/max(ww.sum(),1e-12)
    columns = [s[pick], -np.abs(s1[pick]-s2[pick]), quality(o>0), quality(o==0)]
    if neural is not None:
        neural = np.asarray(neural)
        if neural.shape != (n,) or not np.isin(neural, [0,1]).all():
            raise ValueError('neural must indicate union of round 1 and 2 before exploration')
        columns.append(neural[pick].astype(float))
    mode = f'dual={p2 is not None},k={k},same_formula={same_formula},origin={neural is not None}'
    return Pool(ids,order,pick,np.column_stack(columns),s,mode)

def fit(rows, ridge=.1):
    """Fit a nonnegative base coefficient, other coefficients free.
    rows: independent development queries as (Pool, true_id). One unit of weight per query.
    """
    pairs, weights, mode = [], [], None
    for pool, truth in rows:
        if mode is not None and mode != pool.mode:
            raise ValueError('Do not mix ranking modes')
        mode = pool.mode
        sub = [pool.ids[i] for i in pool.active]
        if truth not in sub or len(sub)<2:
            continue
        i = sub.index(truth)
        diff = pool.features[i] - np.delete(pool.features,i,axis=0)
        pairs.append(diff)
        weights.extend([1/len(diff)]*len(diff))
    if not pairs or ridge <= 0:
        raise ValueError('Need eligible true-vs-negative pairs and positive ridge')
    X = np.vstack(pairs)
    w = np.array(weights)/len(pairs)
    sd = np.maximum(np.sqrt(w @ (X**2)),1e-6)
    X = X/sd
    beta = np.zeros(X.shape[1])
    step = 1/(.25*np.linalg.eigvalsh(X.T @ (X*w[:,None])).max()+ridge)
    # Projected gradient on the convex Bradley-Terry objective.
    for _ in range(5000):
        q = np.exp(-np.logaddexp(0., X@beta))
        new = beta - step*(-X.T @ (w*q) + ridge*beta)
        new[0] = max(0.,new[0])
        if np.max(np.abs(new-beta))<1e-10:
            beta = new
            break
        beta = new
    else:
        raise ArithmeticError('No convergence. Check scaling or increase ridge.')
    return {'mode':mode, 'coef':(beta/sd).tolist(), 'queries':len(pairs),
            'ridge':ridge, 'threshold':None}

def _challenge(pool, model):
    if model['mode'] != pool.mode:
        raise ValueError('Mode mismatch')
    u = pool.features @ np.asarray(model['coef'])
    best = int(np.argmax(u))
    return pool.ids[pool.active[best]], float(u[best]-u[0])

def tune_gate(rows, model):
    """Choose a margin on a separate validation set. Keep base on ties in net wins."""
    events, n = [], 0
    for pool,truth in rows:
        n += 1
        challenger,gap = _challenge(pool,model)
        if gap>0:
            events.append((gap,int(challenger==truth)-int(pool.ids[pool.order[0]]==truth)))
    if not n:
        raise ValueError('No validation rows')
    net,best,tau = 0,0,None
    events.sort(reverse=True)
    for j,(gap,value) in enumerate(events):
        net += value
        if (j+1==len(events) or events[j+1][0] != gap) and net>best:
            tau,best = gap,net
    return dict(model,threshold=tau,validation_net=best,validation_n=n)

def decide(pool, model):
    """Return one proposed winner. Always retain the original list for audit."""
    incumbent = pool.ids[pool.order[0]]
    candidate,margin = _challenge(pool,model)
    tau = model['threshold']
    swap = tau is not None and margin>0 and margin>=tau
    return {'baseline':incumbent,'winner':candidate if swap else incumbent,
            'margin':margin,'swapped':bool(swap)}

def evaluate(rows, model):
    out = dict(n=0, in_pool=0, in_active=0, base_hits=0, hits=0, swaps=0, gains=0, losses=0)
    for pool,truth in rows:
        result = decide(pool,model)
        a,b = result['baseline']==truth,result['winner']==truth
        out['n'] += 1
        out['in_pool'] += int(truth in pool.ids)
        out['in_active'] += int(truth in [pool.ids[i] for i in pool.active])
        out['base_hits'] += int(a)
        out['hits'] += int(b)
        out['swaps'] += int(result['swapped'])
        out['gains'] += int(b and not a)
        out['losses'] += int(a and not b)
    return out
