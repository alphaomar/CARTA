"""Round-3 revision library. Generalises revision/analysis/train_variants.fit() (same folds, seeds, losses, early
stopping and offsets) with the options the round-3 referee asked for:
  kind        'sage' (CARTA layer; identical construction order to lib_bb2.NetB('sage') so seeds reproduce) or
              'linlag' (no hidden layers: linear heads on the neighbour-lagged features [X, AX, A^2X])
  supervised  train on ward labels of training districts (Poisson on census counts + Bernoulli on enumeration)
  group       'district' (default) or 'region' (train on region aggregates only)
  train_frac  keep this share of training districts (random, seeded)
  t_noise, k_noise  multiplicative lognormal noise on training totals T_d / coverage counts K_d
  k_scale     multiply training K_d by this factor (systematic undercount), rounded
  drop        list of feature-name prefixes to remove (satellite-layer removal)
  thr         linkage threshold defining reliable districts (default 0.95, as in the paper)
Seeds: SEED+s; the S1 model uses the totals-only offset (round-2 correction)."""
import os as _os
def _find_root():
    d = _os.path.dirname(_os.path.abspath(__file__))
    while d != _os.path.dirname(d) and not _os.path.exists(_os.path.join(d, 'prepare_data.py')): d = _os.path.dirname(d)
    return d
ROOT = _os.environ.get('CARTA_ROOT', _find_root())  # repository root; set CARTA_ROOT to override
import os, sys, numpy as np, pandas as pd, torch
sys.path.insert(0, ROOT+'/scripts')
import lib_ds as L
from lib_ds import N, DIST, ND, DREG, REG, NR, W, FEAT, sum_op, allocate
torch.set_num_threads(2)
_ei = np.array([[L.idx[a], L.idx[b]] for a, b in zip(L.E.a, L.E.b)]).T; _ei = np.concatenate([_ei, _ei[::-1]], 1)
_degm = np.bincount(_ei[0], minlength=N).astype(np.float32)
AMEAN = torch.sparse_coo_tensor(torch.tensor(_ei), torch.tensor(1 / np.maximum(_degm[_ei[0]], 1)), (N, N)).coalesce()
Xraw = W[FEAT].values.astype(np.float32)

def feats(drop=None):
    keep = [i for i, f in enumerate(FEAT) if not (drop and any(f.startswith(p) or p in f for p in drop))]
    x = Xraw[:, keep]; x = (x - x.mean(0)) / (x.std(0) + 1e-6); return torch.tensor(x)

def lagged(xt):
    ax = torch.sparse.mm(AMEAN, xt); return torch.cat([xt, ax, torch.sparse.mm(AMEAN, ax)], 1)

class Net(torch.nn.Module):
    def __init__(s, kind, d, h=64, k_out=2, drop=0.1, nl=2):
        super().__init__(); s.kind = kind; s.drop = torch.nn.Dropout(drop)
        if kind == 'linlag': s.out = torch.nn.Linear(3 * d, k_out); return
        s.inp = torch.nn.Sequential(torch.nn.Linear(d, h), torch.nn.ReLU())
        s.L = torch.nn.ModuleList([torch.nn.ModuleDict(dict(s=torch.nn.Linear(h, h), n=torch.nn.Linear(h, h))) for _ in range(nl)])
        s.out = torch.nn.Linear(h, k_out)
    def forward(s, x):
        if s.kind == 'linlag': return s.out(x)
        h = s.inp(x)
        for l in s.L:
            z = l['s'](h) + l['n'](torch.sparse.mm(AMEAN, h)); h = s.drop(torch.relu(z)) + h
        return s.out(h)

yc = (W.n - W.new_admin.fillna(0)).clip(lower=0).values.astype(float); enum = (yc > 0).astype(float)
admin = W.new_admin.fillna(0).values
share = W.GID_2.map(L.q.linked_share); has = W.groupby('GID_2').n.transform('sum') > 0

def masks(thr=0.95):
    ev = ((share.fillna(1.0) >= thr) & has).values
    ok = np.zeros(ND, bool); ok[np.unique(DIST[ev])] = True
    ok &= np.bincount(DIST, weights=L.y, minlength=ND) > 0
    return ev, ok

def folds(partition=0):
    """partition 0 = the paper's GroupKFold over regions; partition p>0 = regions shuffled with seed 100+p and
    dealt into 5 folds of (almost) equal numbers of regions."""
    from sklearn.model_selection import GroupKFold
    if partition == 0: return list(GroupKFold(5).split(np.arange(ND), groups=DREG))
    r = np.random.default_rng(100 + partition).permutation(NR); f_of = np.empty(NR, int); f_of[r] = np.arange(NR) % 5
    fd = f_of[DREG]; return [(np.where(fd != k)[0], np.where(fd == k)[0]) for k in range(5)]

def fit(train_d, seed, kind='sage', two_part=True, use_K=False, gamma=1.0, offset='K', supervised=False, group='district',
        train_frac=1.0, t_noise=0.0, k_noise=0.0, k_scale=1.0, drop=None, thr=0.95, h=64, nl=2,
        max_epochs=1500, lr=0.01, wd=1e-3, patience=100):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    _, ok = masks(thr)
    tr = np.where(train_d & ok)[0]
    if train_frac < 1: tr = np.sort(rng.choice(tr, max(4, int(round(train_frac * len(tr)))), replace=False))
    va = rng.choice(tr, max(2, int(.2 * len(tr))), replace=False); trn = np.setdiff1d(tr, va)
    x = feats(drop); d = x.shape[1]
    if kind == 'linlag': x = lagged(x)
    net = Net(kind, d, h=h, k_out=2 if two_part else 1, nl=nl); opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    g, ng = (DIST, ND) if group == 'district' else (REG, NR)
    Tg = np.bincount(g, weights=yc, minlength=ng); Kg = np.bincount(g, weights=enum, minlength=ng)
    if t_noise > 0: Tg = Tg * np.exp(rng.normal(0, t_noise, ng))
    if k_noise > 0: Kg = np.maximum(1.0, np.round(Kg * np.exp(rng.normal(0, k_noise, ng)))) * (Kg > 0)
    if k_scale != 1: Kg = np.maximum(1.0, np.round(Kg * k_scale)) * (Kg > 0)
    if group == 'district': gtr, gva = trn, va
    else:  # region aggregates: a region is used if all its training districts are in the fit (validation) set
        rtr = np.unique(DREG[trn]); rva = np.setdiff1d(np.unique(DREG[va]), rtr)
        if len(rva) == 0: rva = rtr[-1:]; rtr = rtr[:-1]
        gtr, gva = rtr, rva
    wtr = np.isin(DIST, trn)
    if two_part and offset == 'K': off = float(np.log(Tg[gtr].sum() / max(1, Kg[gtr].sum())))
    else: off = float(np.log(Tg[gtr].sum() / np.isin(g, gtr).sum()))
    P = sum_op(g, ng); T = torch.tensor(Tg, dtype=torch.float32); K = torch.tensor(Kg, dtype=torch.float32)
    yt = torch.tensor(yc, dtype=torch.float32); et = torch.tensor(enum, dtype=torch.float32)
    def heads():
        z = net(x)
        if two_part: pi = torch.sigmoid(z[:, 0]); mu = torch.exp(torch.clamp(z[:, 1] + off, max=12)); return pi, mu, pi * mu, z[:, 0]
        lam = torch.exp(torch.clamp(z[:, 0] + off, max=12)); return None, lam, lam, None
    def loss(gs):
        pi, mu, lam, a = heads()
        if supervised:
            w = torch.tensor(np.isin(DIST, gs))
            l = (lam[w] - yt[w] * torch.log(lam[w] + 1e-8)).sum() / yt[w].sum()
            if two_part: l = l + torch.nn.functional.binary_cross_entropy_with_logits(a[w], et[w])
            return l
        gi = torch.tensor(gs)
        muT = torch.sparse.mm(P, lam[:, None]).squeeze(-1)
        l = ((muT - T * torch.log(muT + 1e-8))[gi]).sum() / T[gi].sum()
        if use_K:
            muK = torch.sparse.mm(P, pi[:, None]).squeeze(-1)
            l = l + gamma * ((muK - K * torch.log(muK + 1e-8))[gi]).sum() / K[gi].sum()
        return l
    best = (np.inf, None); bad = 0
    for ep in range(max_epochs):
        net.train(); opt.zero_grad(); l = loss(gtr); l.backward(); opt.step()
        if ep % 5 == 0:
            net.eval()
            with torch.no_grad(): lv = loss(gva).item()
            if lv < best[0] - 1e-6: best = (lv, {k: v.clone() for k, v in net.state_dict().items()}); bad = 0
            else:
                bad += 5
                if bad >= patience: break
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad(): pi, mu, lam, _ = heads()
    return (pi.numpy() if pi is not None else np.full(N, np.nan)), mu.numpy(), lam.numpy()

Tc = np.bincount(DIST, weights=yc, minlength=ND)

def run(cfgs, ns, seed0=8000, partition=0, log=print):
    out = {'yc': yc, 'enum': enum, 'admin': admin, 'rule_alloc': allocate(L.RULE, np.ones(N, bool), tot=Tc), 'rule': L.RULE}
    F = folds(partition)
    for name, cfg in cfgs.items():
        for s in range(ns):
            lam_a = np.zeros(N); pis = np.zeros(N); mus = np.zeros(N); raw = np.zeros(N)
            for tr, te in F:
                dd = np.zeros(ND, bool); dd[tr] = True; pi, mu, lam = fit(dd, seed0 + s, **cfg); tew = np.isin(DIST, te)
                lam_a[tew] = allocate(lam, tew, tot=Tc)[tew]; pis[tew] = pi[tew]; mus[tew] = mu[tew]; raw[tew] = lam[tew]
            for k, v in dict(lam=lam_a, pi=pis, mu=mus, raw=raw).items(): out[f'{name}_s{s}_{k}'] = v
            log(f'{name} seed {s} done')
    return pd.DataFrame(out, index=W.index)
