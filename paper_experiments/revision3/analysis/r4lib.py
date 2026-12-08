"""Round-4 baselines: recent encoders and recent learning-from-aggregates losses, plugged into the CARTA framework.

Everything not named here is identical to r3lib.fit (folds, seeds, district sum pooling, Poisson aggregate losses,
offsets, Adam, early stopping on 20% of training districts, sum-preserving allocation). Only the encoder or the loss
changes, so differences measure the encoder or the loss.

Encoders (all feed the same two hurdle heads, hidden width 64, 2 layers unless stated):
  gps        GraphGPS layer (Rampasek et al., 2022): local message passing (CARTA's mean aggregation) plus full
             multi-head self-attention over all wards (4 heads), summed, then a feed-forward block; batch norm;
             Laplacian positional encodings (8 eigenvectors, random sign flips in training) concatenated to X.
  sgformer   SGFormer (Wu et al., 2023): one layer of simple linear global attention, combined 50/50 with a
             2-layer graph branch (CARTA's mean aggregation), as in the paper's default.
  nagphormer NAGphormer (Chen et al., 2023): Hop2Token sequence [X, AX, ..., A^3 X] (with Laplacian PE), one
             Transformer encoder layer (4 heads), attention-based readout over hops.
  pegnn      PE-GNN (Klemmer et al., 2023): learned encoding of ward centroid coordinates (multi-scale sinusoids
             followed by a linear layer) concatenated to X, then the CARTA encoder. The auxiliary spatial
             autocorrelation task needs ward-level outputs and is omitted (no ward labels in training).
Losses (CARTA encoder):
  instance   instance-level loss (Javanmard et al., 2024): every ward of district d gets the bag mean T_d/n_d as its
             count label (Poisson) and K_d/n_d as its coverage label (binary cross-entropy).
  easyllp    EasyLLP (Busa-Fekete et al., 2023) for the coverage head: debiased instance loss with soft label
             k(alpha_d - p) + p, alpha_d = K_d/n_d, k = n_d, p = mean of alpha_d over training districts;
             the count head keeps CARTA's aggregate Poisson loss on T_d. The paper's guarantee needs a bounded loss,
             so the coverage loss is the squared (Brier) loss; cross-entropy diverged with district-sized bags.
"""
import numpy as np, torch, scipy.sparse as sp, scipy.sparse.linalg as sla
import r3lib as R
from lib_ds import N, DIST, ND, sum_op

torch.set_num_threads(2)
A = R.AMEAN

def _lap_pe(k=8):
    e = R._ei; w = np.ones(e.shape[1]); Am = sp.coo_matrix((w, (e[0], e[1])), shape=(N, N)).tocsr(); Am.data[:] = 1
    d = np.asarray(Am.sum(1)).ravel(); dinv = sp.diags(1 / np.sqrt(np.maximum(d, 1)))
    L = sp.eye(N) - dinv @ Am @ dinv
    import scipy.linalg as la                      # dense and deterministic (N = 3,663)
    vals, vecs = la.eigh(L.toarray(), subset_by_index=[0, k])
    vecs = vecs * np.sign(vecs[np.abs(vecs).argmax(0), np.arange(k + 1)])   # fix signs (random flips in training)
    return torch.tensor(vecs[:, 1:], dtype=torch.float32)
LAPPE = _lap_pe()
COORD = torch.tensor(np.c_[R.W.cx.values, R.W.cy.values], dtype=torch.float32)

class MP(torch.nn.Module):          # CARTA mean-aggregation message passing (no residual inside)
    def __init__(s, h): super().__init__(); s.s = torch.nn.Linear(h, h); s.n = torch.nn.Linear(h, h)
    def forward(s, h): return s.s(h) + s.n(torch.sparse.mm(A, h))

class Heads(torch.nn.Module):
    def __init__(s, h): super().__init__(); s.out = torch.nn.Linear(h, 2)

class GPS(torch.nn.Module):
    def __init__(s, d, h=64, nl=2, heads=4, drop=0.1):
        super().__init__(); s.inp = torch.nn.Linear(d + LAPPE.shape[1], h)
        s.mp = torch.nn.ModuleList([MP(h) for _ in range(nl)])
        s.att = torch.nn.ModuleList([torch.nn.MultiheadAttention(h, heads, dropout=drop, batch_first=True) for _ in range(nl)])
        s.ffn = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(h, 2 * h), torch.nn.ReLU(), torch.nn.Dropout(drop), torch.nn.Linear(2 * h, h)) for _ in range(nl)])
        s.n1 = torch.nn.ModuleList([torch.nn.BatchNorm1d(h) for _ in range(nl)]); s.n2 = torch.nn.ModuleList([torch.nn.BatchNorm1d(h) for _ in range(nl)])
        s.n3 = torch.nn.ModuleList([torch.nn.BatchNorm1d(h) for _ in range(nl)]); s.drop = torch.nn.Dropout(drop); s.out = torch.nn.Linear(h, 2)
    def forward(s, x):
        pe = LAPPE * (torch.randint(0, 2, (1, LAPPE.shape[1])) * 2 - 1) if s.training else LAPPE
        h = s.inp(torch.cat([x, pe], 1))
        for mp, att, ffn, n1, n2, n3 in zip(s.mp, s.att, s.ffn, s.n1, s.n2, s.n3):
            hl = n1(h + s.drop(torch.relu(mp(h))))
            ha, _ = att(h[None], h[None], h[None], need_weights=False); ha = n2(h + s.drop(ha[0]))
            h = hl + ha; h = n3(h + ffn(h))
        return s.out(h)

class LinAttn(torch.nn.Module):     # multi-head kernelised linear attention, phi = elu + 1 (linear in N)
    def __init__(s, h, heads=4, drop=0.1):
        super().__init__(); s.H = heads; s.qkv = torch.nn.Linear(h, 3 * h); s.o = torch.nn.Linear(h, h); s.drop = torch.nn.Dropout(drop)
    def forward(s, h):
        n, d = h.shape; q, k, v = s.qkv(h).view(n, 3, s.H, d // s.H).unbind(1)
        q, k = torch.nn.functional.elu(q) + 1, torch.nn.functional.elu(k) + 1
        kv = torch.einsum('nhd,nhe->hde', k, v); z = 1 / (torch.einsum('nhd,hd->nh', q, k.sum(0)) + 1e-6)
        return s.drop(s.o(torch.einsum('nhd,hde,nh->nhe', q, kv, z).reshape(n, d)))

class GPSlin(GPS):                  # GPS recipe with a linear-cost global attention module
    def __init__(s, d, h=64, nl=2, heads=4, drop=0.1):
        super().__init__(d, h, nl, heads, drop); s.att = torch.nn.ModuleList([LinAttn(h, heads, drop) for _ in range(nl)])
    def forward(s, x):
        pe = LAPPE * (torch.randint(0, 2, (1, LAPPE.shape[1])) * 2 - 1) if s.training else LAPPE
        h = s.inp(torch.cat([x, pe], 1))
        for mp, att, ffn, n1, n2, n3 in zip(s.mp, s.att, s.ffn, s.n1, s.n2, s.n3):
            hl = n1(h + s.drop(torch.relu(mp(h)))); ha = n2(h + att(h)); h = hl + ha; h = n3(h + ffn(h))
        return s.out(h)

class SGFormer(torch.nn.Module):
    def __init__(s, d, h=64, nl=2, drop=0.1, alpha=0.5):
        super().__init__(); s.alpha = alpha; s.inp = torch.nn.Linear(d, h); s.ln = torch.nn.LayerNorm(h)
        s.q = torch.nn.Linear(h, h); s.k = torch.nn.Linear(h, h); s.v = torch.nn.Linear(h, h)
        s.ginp = torch.nn.Linear(d, h); s.mp = torch.nn.ModuleList([MP(h) for _ in range(nl)])
        s.drop = torch.nn.Dropout(drop); s.out = torch.nn.Linear(h, 2)
    def forward(s, x):
        z = s.ln(torch.relu(s.inp(x)))
        q, k, v = s.q(z), s.k(z), s.v(z); q = q / q.norm(dim=1, keepdim=True); k = k / k.norm(dim=1, keepdim=True)
        n = x.shape[0]; num = v + (q @ (k.T @ v)) / n; den = 1 + (q @ k.sum(0, keepdim=True).T) / n
        zg = s.drop(num / den)                     # SGFormer simple global attention (one layer, linear in N)
        g = torch.relu(s.ginp(x))
        for mp in s.mp: g = g + s.drop(torch.relu(mp(g)))
        return s.out(s.alpha * zg + (1 - s.alpha) * g)

class NAGphormer(torch.nn.Module):
    def __init__(s, d, h=64, hops=3, heads=4, drop=0.1):
        super().__init__(); s.hops = hops; s.inp = torch.nn.Linear(d + LAPPE.shape[1], h)
        s.enc = torch.nn.TransformerEncoderLayer(h, heads, 2 * h, drop, batch_first=True, norm_first=True)
        s.read = torch.nn.Linear(2 * h, 1); s.drop = torch.nn.Dropout(drop); s.out = torch.nn.Linear(h, 2); s.cache = None
    def tokens(s, x):
        z = torch.cat([x, LAPPE], 1); toks = [z]
        for _ in range(s.hops): toks.append(torch.sparse.mm(A, toks[-1]))
        return torch.stack(toks, 1)                # (N, hops+1, d)
    def forward(s, x):
        if s.cache is None: s.cache = s.tokens(x)
        t = s.enc(s.inp(s.cache)); node, nb = t[:, :1], t[:, 1:]
        a = torch.softmax(s.read(torch.cat([node.expand_as(nb), nb], 2)), 1)
        return s.out(s.drop(node[:, 0] + (a * nb).sum(1)))

class PEGNN(torch.nn.Module):
    def __init__(s, d, h=64, nl=2, drop=0.1, scales=8, pe_dim=16):
        super().__init__()
        c = (COORD - COORD.mean(0)) / COORD.std(0); lam = torch.logspace(-1, 1, scales)
        ang = c[:, :, None] / lam[None, None, :]; s.register_buffer('sin', torch.cat([torch.sin(ang), torch.cos(ang)], 2).reshape(N, -1))
        s.pe = torch.nn.Linear(s.sin.shape[1], pe_dim)
        s.inp = torch.nn.Sequential(torch.nn.Linear(d + pe_dim, h), torch.nn.ReLU())
        s.mp = torch.nn.ModuleList([MP(h) for _ in range(nl)]); s.drop = torch.nn.Dropout(drop); s.out = torch.nn.Linear(h, 2)
    def forward(s, x):
        h = s.inp(torch.cat([x, torch.relu(s.pe(s.sin))], 1))
        for mp in s.mp: h = s.drop(torch.relu(mp(h))) + h
        return s.out(h)

class CARTAenc(torch.nn.Module):      # same as r3lib.Net('sage'), kept for the loss variants
    def __init__(s, d): super().__init__(); s.net = R.Net('sage', d)
    def forward(s, x): return s.net(x)

ENC = {'gps': GPS, 'gpslin': GPSlin, 'sgformer': SGFormer, 'nagphormer': NAGphormer, 'pegnn': PEGNN, 'carta': CARTAenc}

def fit(train_d, seed, enc='carta', loss_kind='bag', gamma=1.0, max_epochs=1500, lr=0.01, wd=1e-3, patience=100):
    rng = np.random.default_rng(seed); torch.manual_seed(seed)
    _, ok = R.masks(0.95); tr = np.where(train_d & ok)[0]
    va = rng.choice(tr, max(2, int(.2 * len(tr))), replace=False); trn = np.setdiff1d(tr, va)
    x = R.feats(None); net = ENC[enc](x.shape[1])
    opt = torch.optim.Adam(net.parameters(), lr=lr, weight_decay=wd)
    Tg = np.bincount(DIST, weights=R.yc, minlength=ND); Kg = np.bincount(DIST, weights=R.enum, minlength=ND); nd = np.bincount(DIST, minlength=ND)
    off = float(np.log(Tg[trn].sum() / max(1, Kg[trn].sum())))
    P = sum_op(DIST, ND); T = torch.tensor(Tg, dtype=torch.float32); K = torch.tensor(Kg, dtype=torch.float32)
    tbar = torch.tensor((Tg / np.maximum(nd, 1))[DIST], dtype=torch.float32); abar = torch.tensor((Kg / np.maximum(nd, 1))[DIST], dtype=torch.float32)
    p_hat = float(np.mean(Kg[trn] / nd[trn])); soft = torch.tensor((nd * (Kg / np.maximum(nd, 1) - p_hat) + p_hat)[DIST], dtype=torch.float32)
    def heads():
        z = net(x); pi = torch.sigmoid(z[:, 0]); mu = torch.exp(torch.clamp(z[:, 1] + off, max=12)); return pi, mu, pi * mu, z[:, 0]
    def loss(ds):
        pi, mu, lam, a = heads(); di = torch.tensor(ds); w = torch.tensor(np.isin(DIST, ds))
        if loss_kind == 'instance':
            l = (lam[w] - tbar[w] * torch.log(lam[w] + 1e-8)).sum() / tbar[w].sum()
            return l + gamma * torch.nn.functional.binary_cross_entropy_with_logits(a[w], abar[w])
        LT = torch.sparse.mm(P, lam[:, None]).squeeze(-1)
        l = ((LT - T * torch.log(LT + 1e-8))[di]).sum() / T[di].sum()
        if loss_kind == 'easyllp':
            # EasyLLP needs a bounded loss (soft labels leave [0,1] when bags are large): squared (Brier) loss on pi
            pw = pi[w]; return l + gamma * (soft[w] * (pw - 1) ** 2 + (1 - soft[w]) * pw ** 2).mean()
        LK = torch.sparse.mm(P, pi[:, None]).squeeze(-1)
        return l + gamma * ((LK - K * torch.log(LK + 1e-8))[di]).sum() / K[di].sum()
    best = (np.inf, None); bad = 0
    for ep in range(max_epochs):
        net.train(); opt.zero_grad(); l = loss(trn); l.backward(); opt.step()
        if ep % 5 == 0:
            net.eval()
            with torch.no_grad(): lv = loss(va).item()
            if lv < best[0] - 1e-6: best = (lv, {k: v.clone() for k, v in net.state_dict().items()}); bad = 0
            else:
                bad += 5
                if bad >= patience: break
    net.load_state_dict(best[1]); net.eval()
    with torch.no_grad(): pi, mu, lam, _ = heads()
    return pi.numpy(), mu.numpy(), lam.numpy(), (ep, best[0])

def run(cfgs, ns, seed0=8000, log=print):
    import pandas as pd
    out = {'yc': R.yc, 'enum': R.enum, 'admin': R.admin, 'rule_alloc': R.allocate(R.L.RULE, np.ones(N, bool), tot=R.Tc), 'rule': R.L.RULE}
    F = R.folds(0)
    for name, cfg in cfgs.items():
        for s in range(ns):
            lam_a = np.zeros(N); pis = np.zeros(N); mus = np.zeros(N); eps = []
            for tr, te in F:
                dd = np.zeros(ND, bool); dd[tr] = True; pi, mu, lam, ep = fit(dd, seed0 + s, **cfg); tew = np.isin(DIST, te); eps.append(ep)
                lam_a[tew] = R.allocate(lam, tew, tot=R.Tc)[tew]; pis[tew] = pi[tew]; mus[tew] = mu[tew]
            for k, v in dict(lam=lam_a, pi=pis, mu=mus).items(): out[f'{name}_s{s}_{k}'] = v
            log(f'{name} seed {s} done (epochs {eps})')
    return pd.DataFrame(out, index=R.W.index)
