"""[revision copy of scripts/lib_backbones.py; adds mlplag = no-graph network on [X, A X, A^2 X]]
Message-passing backbones for HAGNN, all with the same encoder input, hidden width and output heads.
  sage : residual mean-aggregation layers (GraphSAGE-style; the model used in rounds 2-4)
  gcn  : residual GCN layers with symmetric normalisation and self-loops (Kipf & Welling 2017)
  gat  : residual multi-head graph attention layers (Velickovic et al. 2018), 4 heads x 16
  appnp: MLP followed by K=10 personalised-PageRank propagation steps, alpha=0.1 (Gasteiger et al. 2019)
  sgc  : linear heads on pre-propagated features A_hat^2 X (Wu et al. 2019)
  mlp  : same encoder and heads, no graph (ablation)
Pure PyTorch (no torch_geometric)."""
import numpy as np, torch
from lib_ds import X, N, E, W, idx
torch.set_num_threads(2)
_ei=np.array([[idx[a],idx[b]] for a,b in zip(E.a,E.b)]).T; _ei=np.concatenate([_ei,_ei[::-1]],1)
SRC=torch.tensor(_ei[0]); DST=torch.tensor(_ei[1])
# GCN normalised adjacency with self-loops
_sl=np.arange(N); _r=np.concatenate([_ei[0],_sl]); _c=np.concatenate([_ei[1],_sl])
_deg=np.bincount(_r,minlength=N).astype(np.float32)
_val=1/np.sqrt(_deg[_r]*_deg[_c])
AHAT=torch.sparse_coo_tensor(torch.tensor(np.vstack([_r,_c])),torch.tensor(_val,dtype=torch.float32),(N,N)).coalesce()
_degm=np.bincount(_ei[0],minlength=N).astype(np.float32)
AMEAN=torch.sparse_coo_tensor(torch.tensor(_ei),torch.tensor(1/np.maximum(_degm[_ei[0]],1)),(N,N)).coalesce()
XT=torch.tensor(X)
XSGC=torch.sparse.mm(AHAT,torch.sparse.mm(AHAT,XT))  # A_hat^2 X, fixed
_AX=torch.sparse.mm(AMEAN,XT); XLAG=torch.cat([XT,_AX,torch.sparse.mm(AMEAN,_AX)],1)  # [X, A X, A^2 X] (mean aggregation), fixed

class GATLayer(torch.nn.Module):
    def __init__(s,h,heads=4):
        super().__init__(); s.H=heads; s.dh=h//heads; s.lin=torch.nn.Linear(h,heads*s.dh,bias=False)
        s.a_src=torch.nn.Parameter(torch.randn(heads,s.dh)*0.1); s.a_dst=torch.nn.Parameter(torch.randn(heads,s.dh)*0.1)
        s.src=torch.cat([SRC,torch.arange(N)]); s.dst=torch.cat([DST,torch.arange(N)])  # with self-loops
    def forward(s,h):
        z=s.lin(h).view(-1,s.H,s.dh)
        e=torch.nn.functional.leaky_relu((z[s.src]*s.a_src).sum(-1)+(z[s.dst]*s.a_dst).sum(-1),0.2)  # [E,H]
        e=e-e.max()
        w=torch.exp(e); den=torch.zeros(N,s.H).index_add_(0,s.dst,w)
        alpha=w/den[s.dst].clamp_min(1e-12)
        out=torch.zeros(N,s.H,s.dh).index_add_(0,s.dst,alpha.unsqueeze(-1)*z[s.src])
        return out.reshape(N,-1)

class NetB(torch.nn.Module):
    def __init__(s,kind,d=X.shape[1],h=64,k_out=2,drop=0.1,L=2,K=10,alpha=0.1):
        super().__init__(); s.kind=kind; s.drop=torch.nn.Dropout(drop); s.K=K; s.alpha=alpha
        if kind=='mlplag': d=XLAG.shape[1]
        if kind=='sgc': s.out=torch.nn.Linear(d,k_out); return
        s.inp=torch.nn.Sequential(torch.nn.Linear(d,h),torch.nn.ReLU())
        if kind=='sage': s.L=torch.nn.ModuleList([torch.nn.ModuleDict(dict(s=torch.nn.Linear(h,h),n=torch.nn.Linear(h,h))) for _ in range(L)])
        elif kind=='gcn': s.L=torch.nn.ModuleList([torch.nn.Linear(h,h) for _ in range(L)])
        elif kind=='gat': s.L=torch.nn.ModuleList([GATLayer(h) for _ in range(L)])
        elif kind=='appnp': s.L=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(h,h),torch.nn.ReLU())])
        elif kind in ('mlp','mlplag'): s.L=torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(h,h)) for _ in range(L)])
        s.out=torch.nn.Linear(h,k_out)
    def forward(s,x=None,*args):
        if s.kind=='sgc': return s.out(s.drop(XSGC))
        h=s.inp(XLAG if s.kind=='mlplag' else XT)
        for l in s.L:
            if s.kind=='sage': z=l['s'](h)+l['n'](torch.sparse.mm(AMEAN,h))
            elif s.kind=='gcn': z=torch.sparse.mm(AHAT,l(h))
            elif s.kind=='gat': z=l(h)
            else: z=l(h)
            h=s.drop(torch.relu(z))+h
        o=s.out(h)
        if s.kind=='appnp':
            z0=o; z=o
            for _ in range(s.K): z=(1-s.alpha)*torch.sparse.mm(AHAT,z)+s.alpha*z0
            o=z
        return o
