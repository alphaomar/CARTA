"""The CARTA network: a residual mean-aggregation (GraphSAGE-style) encoder with hurdle output heads.

    H^0 = ReLU(X W_in)
    H^l = H^{l-1} + Dropout(ReLU(H^{l-1} W_s + A_mean H^{l-1} W_n)),  l = 1..L
    two-part:  pi_i = sigmoid(o_i1),  mu_i = exp(o_i2 + c),  lambda_i = pi_i mu_i
    one-part:  lambda_i = exp(o_i1 + c)
c is a fixed offset set from the training aggregates (see `carta.train`). Layer construction order matches the code used
for the paper, so the same seed gives the same initial weights.
"""
from __future__ import annotations
import torch


class CARTA(torch.nn.Module):
    def __init__(self, d_in: int, hidden: int = 64, layers: int = 2, two_part: bool = True, dropout: float = 0.1,
                 linear: bool = False):
        super().__init__()
        self.two_part, self.linear = two_part, linear
        k = 2 if two_part else 1
        self.drop = torch.nn.Dropout(dropout)
        if linear:            # log-linear baseline on neighbour-lagged features [X, AX, A^2X]
            self.out = torch.nn.Linear(3 * d_in, k); return
        self.inp = torch.nn.Sequential(torch.nn.Linear(d_in, hidden), torch.nn.ReLU())
        self.L = torch.nn.ModuleList([torch.nn.ModuleDict(dict(s=torch.nn.Linear(hidden, hidden), n=torch.nn.Linear(hidden, hidden)))
                                      for _ in range(layers)])
        self.out = torch.nn.Linear(hidden, k)

    def forward(self, x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
        """Raw outputs o (N, 1 or 2). For the linear baseline `x` must already be the lagged features."""
        if self.linear: return self.out(x)
        h = self.inp(x)
        for l in self.L:
            h = self.drop(torch.relu(l['s'](h) + l['n'](torch.sparse.mm(A, h)))) + h
        return self.out(h)

    def heads(self, x: torch.Tensor, A: torch.Tensor, offset: float):
        """Return (pi, mu, lambda, coverage logit). pi and the logit are None for the one-part model."""
        o = self.forward(x, A)
        if self.two_part:
            pi = torch.sigmoid(o[:, 0]); mu = torch.exp(torch.clamp(o[:, 1] + offset, max=12))
            return pi, mu, pi * mu, o[:, 0]
        lam = torch.exp(torch.clamp(o[:, 0] + offset, max=12))
        return None, lam, lam, None


def lagged(x: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    ax = torch.sparse.mm(A, x); return torch.cat([x, ax, torch.sparse.mm(A, ax)], 1)
