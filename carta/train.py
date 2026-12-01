"""Training CARTA from district aggregates, and cross-validated prediction.

Settings
  'S2'  two-part model trained on district totals T_d and coverage counts K_d   (loss L_T + gamma L_K)
  'S1'  two-part model trained on totals only                                    (loss L_T)
  '1P'  one-part model trained on totals                                         (loss L_T)
L_T = sum_d (Lambda_d - T_d log Lambda_d) / sum_d T_d,  Lambda_d = sum_{i in d} lambda_i   (Poisson, sum pooling)
L_K = sum_d (Pi_d - K_d log Pi_d) / sum_d K_d,          Pi_d = sum_{i in d} pi_i
Offsets: S2 uses c = log(sum T / sum K); S1 and 1P use c = log(sum T / number of training wards).
Early stopping on the loss of 20% of the training districts (checked every 5 epochs, patience 100 epochs).
"""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import torch
from .data import WardData
from .model import CARTA, lagged
from .allocate import allocate


@dataclass
class Config:
    setting: str = 'S2'          # 'S2', 'S1' or '1P'
    hidden: int = 64
    layers: int = 2
    dropout: float = 0.1
    gamma: float = 1.0           # weight of the coverage loss in S2
    lr: float = 0.01
    weight_decay: float = 1e-3
    max_epochs: int = 1500
    patience: int = 100
    linear: bool = False         # log-linear baseline on [X, AX, A^2X] instead of the graph network
    supervised: bool = False     # reference trained on ward labels of the training districts
    train_frac: float = 1.0      # use a random share of the training districts
    k_noise: float = 0.0         # multiplicative lognormal noise on training K_d
    t_noise: float = 0.0         # multiplicative lognormal noise on training T_d

    @property
    def two_part(self) -> bool: return self.setting in ('S1', 'S2')
    @property
    def use_K(self) -> bool: return self.setting == 'S2'


def _sum_op(g, ng, n):
    return torch.sparse_coo_tensor(torch.tensor(np.vstack([g, np.arange(n)])), torch.ones(n), (ng, n)).coalesce()


def fit(data: WardData, train_districts: np.ndarray, seed: int, cfg: Config = Config(), A: torch.Tensor | None = None):
    """Train one model on the districts flagged in `train_districts` (boolean, length n_districts).
    Returns numpy arrays (pi, mu, lam) for all wards; pi is NaN for the one-part model."""
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    A = data.mean_adjacency() if A is None else A
    rel = data.reliable if data.reliable is not None else np.ones(data.n_districts, bool)
    tr = np.where(train_districts & rel)[0]
    if cfg.train_frac < 1: tr = np.sort(rng.choice(tr, max(4, int(round(cfg.train_frac * len(tr)))), replace=False))
    va = rng.choice(tr, max(2, int(.2 * len(tr))), replace=False); trn = np.setdiff1d(tr, va)
    x = torch.tensor(data.X)
    if cfg.linear: x = lagged(x, A)
    net = CARTA(data.X.shape[1], cfg.hidden, cfg.layers, cfg.two_part, cfg.dropout, cfg.linear)
    opt = torch.optim.Adam(net.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    g, ng = data.district, data.n_districts
    y, e = data.y, data.enumerated
    Tg = np.bincount(g, weights=y, minlength=ng); Kg = np.bincount(g, weights=e, minlength=ng)
    if cfg.t_noise > 0: Tg = Tg * np.exp(rng.normal(0, cfg.t_noise, ng))
    if cfg.k_noise > 0: Kg = np.maximum(1.0, np.round(Kg * np.exp(rng.normal(0, cfg.k_noise, ng)))) * (Kg > 0)
    if cfg.two_part and cfg.use_K: off = float(np.log(Tg[trn].sum() / max(1, Kg[trn].sum())))
    else: off = float(np.log(Tg[trn].sum() / np.isin(g, trn).sum()))
    P = _sum_op(g, ng, data.n); T = torch.tensor(Tg, dtype=torch.float32); K = torch.tensor(Kg, dtype=torch.float32)
    yt = torch.tensor(y, dtype=torch.float32); et = torch.tensor(e, dtype=torch.float32)

    def loss(ds):
        pi, mu, lam, logit = net.heads(x, A, off)
        if cfg.supervised:
            w = torch.tensor(np.isin(g, ds))
            l = (lam[w] - yt[w] * torch.log(lam[w] + 1e-8)).sum() / yt[w].sum()
            if cfg.two_part:
                l = l + torch.nn.functional.binary_cross_entropy_with_logits(logit[w], et[w])
            return l
        di = torch.tensor(ds)
        LT = torch.sparse.mm(P, lam[:, None]).squeeze(-1)
        l = ((LT - T * torch.log(LT + 1e-8))[di]).sum() / T[di].sum()
        if cfg.use_K:
            LK = torch.sparse.mm(P, pi[:, None]).squeeze(-1)
            l = l + cfg.gamma * ((LK - K * torch.log(LK + 1e-8))[di]).sum() / K[di].sum()
        return l

    best, state, bad = np.inf, None, 0
    for ep in range(cfg.max_epochs):
        net.train(); opt.zero_grad(); l = loss(trn); l.backward(); opt.step()
        if ep % 5 == 0:
            net.eval()
            with torch.no_grad(): lv = loss(va).item()
            if lv < best - 1e-6: best, state, bad = lv, {k: v.clone() for k, v in net.state_dict().items()}, 0
            else:
                bad += 5
                if bad >= cfg.patience: break
    net.load_state_dict(state); net.eval()
    with torch.no_grad(): pi, mu, lam, _ = net.heads(x, A, off)
    return (pi.numpy() if pi is not None else np.full(data.n, np.nan)), mu.numpy(), lam.numpy()


def region_folds(data: WardData, k: int = 5, partition: int = 0):
    """Region-grouped folds over districts. partition=0 is scikit-learn's GroupKFold (the paper's folds);
    partition=p>0 shuffles regions with seed 100+p and deals them into k folds."""
    dreg = data.district_region()
    if partition == 0:
        from sklearn.model_selection import GroupKFold
        return list(GroupKFold(k).split(np.arange(data.n_districts), groups=dreg))
    r = np.random.default_rng(100 + partition).permutation(data.n_regions); f = np.empty(data.n_regions, int); f[r] = np.arange(data.n_regions) % k
    fd = f[dreg]; return [(np.where(fd != j)[0], np.where(fd == j)[0]) for j in range(k)]


def cross_validate(data: WardData, cfg: Config = Config(), seeds=(8000, 8001, 8002, 8003, 8004), folds=None, verbose=False):
    """Out-of-fold predictions, averaged over seeds (the ensemble used in the paper).
    Returns dict with 'pi', 'mu' (seed means), 'lam' (pi*mu of the means; mu for the one-part model) and 'alloc'
    (each seed's allocation of the district totals, averaged over seeds)."""
    folds = region_folds(data) if folds is None else folds
    A = data.mean_adjacency(); T = data.totals(); out = {k: np.zeros(data.n) for k in ('pi', 'mu', 'lam', 'alloc')}
    for s in seeds:
        for tr, te in folds:
            dd = np.zeros(data.n_districts, bool); dd[tr] = True
            pi, mu, lam = fit(data, dd, s, cfg, A)
            tew = np.isin(data.district, te)
            out['alloc'][tew] += allocate(lam, data.district, T)[tew] / len(seeds)
            for k, v in (('pi', pi), ('mu', mu)): out[k][tew] += v[tew] / len(seeds)
        if verbose: print(f'  seed {s} done', flush=True)
    if cfg.two_part: out['lam'] = out['pi'] * out['mu']
    else: out['pi'][:] = np.nan; out['lam'] = out['mu'].copy()
    return out
