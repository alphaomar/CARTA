"""Attention variants of the HAGNN message-passing layer (extension experiment, 20 Nov 2026).
Same encoder (19->64, ReLU), residual + dropout + ReLU update, and output heads as lib_bb2.NetB; only the
neighbour-aggregation operator changes. Pure PyTorch.
  gatv2     : GATv2 dynamic attention (Brody et al.), 4 heads x 16, self-loops, no separate self weight
  attsage   : mean-aggregation layer with the neighbour mean replaced by a GATv2-attention-weighted sum
              over neighbours (no self-loop); separate self weight W_s kept  ->  z = W_s h_i + sum_j a_ij W_n h_j
  transconv : transformer-style graph attention (scaled dot product q_i.k_j over neighbours, 4 heads) with a
              separate root weight  ->  z = W_s h_i + sum_j a_ij W_v h_j
  sage_datt : the main mean-aggregation layers, followed by one masked multi-head self-attention block over the
              wards of the same district (district context learned by attention), residual
Attention softmax is taken per receiving ward, with a per-ward max for numerical stability."""
import warnings; warnings.filterwarnings('ignore',message='index_reduce')
import numpy as np, torch
from lib_ds import X, N, DIST
from lib_bb2 import SRC, DST, AMEAN, XT
F=torch.nn.functional

def seg_softmax(e,dst,n):
    """softmax of edge scores e [E,H] over edges sharing the same dst."""
    m=torch.zeros(n,e.shape[1]).index_reduce_(0,dst,e.detach(),'amax',include_self=False)
    w=torch.exp(e-m[dst]); den=torch.zeros(n,e.shape[1]).index_add_(0,dst,w)
    return w/den[dst].clamp_min(1e-12)

class GATv2(torch.nn.Module):
    """returns sum_j a_ij W_l h_j over edges (src j -> dst i); self_loops adds i->i."""
    def __init__(s,h,heads=4,self_loops=True):
        super().__init__(); s.H=heads; s.dh=h//heads
        s.Wl=torch.nn.Linear(h,h,bias=False); s.Wr=torch.nn.Linear(h,h,bias=False)
        s.a=torch.nn.Parameter(torch.randn(heads,s.dh)*0.1)
        s.src=torch.cat([SRC,torch.arange(N)]) if self_loops else SRC; s.dst=torch.cat([DST,torch.arange(N)]) if self_loops else DST
        s.last_alpha=None
    def forward(s,h):
        zl=s.Wl(h).view(-1,s.H,s.dh); zr=s.Wr(h).view(-1,s.H,s.dh)
        e=(F.leaky_relu(zl[s.src]+zr[s.dst],0.2)*s.a).sum(-1)
        al=seg_softmax(e,s.dst,N); s.last_alpha=al.detach()
        return torch.zeros(N,s.H,s.dh).index_add_(0,s.dst,al.unsqueeze(-1)*zl[s.src]).reshape(N,-1)

class DotAtt(torch.nn.Module):
    """scaled dot-product attention over given (src,dst) pairs: sum_j a_ij W_v h_j."""
    def __init__(s,h,src,dst,heads=4):
        super().__init__(); s.H=heads; s.dh=h//heads; s.src=src; s.dst=dst
        s.q=torch.nn.Linear(h,h); s.k=torch.nn.Linear(h,h); s.v=torch.nn.Linear(h,h); s.last_alpha=None
    def forward(s,h):
        q=s.q(h).view(-1,s.H,s.dh); k=s.k(h).view(-1,s.H,s.dh); v=s.v(h).view(-1,s.H,s.dh)
        e=(q[s.dst]*k[s.src]).sum(-1)/np.sqrt(s.dh)
        al=seg_softmax(e,s.dst,N); s.last_alpha=al.detach()
        return torch.zeros(N,s.H,s.dh).index_add_(0,s.dst,al.unsqueeze(-1)*v[s.src]).reshape(N,-1)

# all ordered pairs of wards in the same district (including self) for district self-attention
_d=DIST; _pairs=[(i,j) for dd in np.unique(_d) for idx_ in [np.where(_d==dd)[0]] for i in idx_ for j in idx_]
DSRC=torch.tensor([p[1] for p in _pairs]); DDST=torch.tensor([p[0] for p in _pairs])

class NetA(torch.nn.Module):
    def __init__(s,kind,d=X.shape[1],h=64,k_out=2,drop=0.1,L=2,heads=4):
        super().__init__(); s.kind=kind; s.drop=torch.nn.Dropout(drop)
        s.inp=torch.nn.Sequential(torch.nn.Linear(d,h),torch.nn.ReLU())
        if kind=='gatv2': s.L=torch.nn.ModuleList([GATv2(h,heads,True) for _ in range(L)])
        elif kind=='attsage': s.L=torch.nn.ModuleList([torch.nn.ModuleDict(dict(s=torch.nn.Linear(h,h),att=GATv2(h,heads,False))) for _ in range(L)])
        elif kind=='transconv': s.L=torch.nn.ModuleList([torch.nn.ModuleDict(dict(s=torch.nn.Linear(h,h),att=DotAtt(h,SRC,DST,heads))) for _ in range(L)])
        elif kind=='sage_datt':
            s.L=torch.nn.ModuleList([torch.nn.ModuleDict(dict(s=torch.nn.Linear(h,h),n=torch.nn.Linear(h,h))) for _ in range(L)])
            s.datt=DotAtt(h,DSRC,DDST,heads); s.dout=torch.nn.Linear(h,h)
        else: raise ValueError(kind)
        s.out=torch.nn.Linear(h,k_out)
    def forward(s,x=None,*args):
        h=s.inp(XT)
        for l in s.L:
            if s.kind=='gatv2': z=l(h)
            elif s.kind in ('attsage','transconv'): z=l['s'](h)+l['att'](h)
            else: z=l['s'](h)+l['n'](torch.sparse.mm(AMEAN,h))
            h=s.drop(torch.relu(z))+h
        if s.kind=='sage_datt': h=h+s.drop(torch.relu(s.dout(s.datt(h))))
        return s.out(h)
