"""Ward data: features, contiguity graph, district/region membership and (optionally) register counts.

`WardData` is the single container the rest of the package works on. Build it with
`load_tanzania()` (public features + your licensed NBS counts) or `make_synthetic()` (a simulated register with the same
structure, so the code runs without NBS access).
"""
from __future__ import annotations
import os
from dataclasses import dataclass, field
import numpy as np
import pandas as pd
import torch

#: features used in the paper (columns of data/ward_features.csv)
FEATURES = ['log_viirs23', 'log_viirs13', 'log_litpix23', 'log_bld_t30_23', 'log_bld_t50_23', 'log_bld_t70_23',
            'log_bld_t50_16', 'log_ghsl20', 'log_ghsl00', 'log_ghsl20_nres', 'log_wsf15', 'log_wsf00', 'log_area_km2',
            'g_viirs', 'g_bld', 'g_ghsl', 'g_wsf', 'log_dens_bld', 'deg']


@dataclass
class WardData:
    """Everything a CARTA run needs, indexed by ward 0..N-1.

    Attributes
    ----------
    ids : ward identifiers (e.g. GADM GID_3)
    X : standardised feature matrix (N, d), float32
    edges : (2, E) array of undirected contiguity edges (each pair once)
    district, region : integer codes 0..ND-1 and 0..NR-1
    rule : satellite allocation weight used as the baseline (sqrt(lights x buildings))
    y : census-enumerated register count per ward, or None if unknown
    admin : records from administrative sources per ward (for the coverage-gap check), or None
    reliable : boolean per district; districts whose totals can be used for training and scoring
    feature_names : names of the columns of X
    """
    ids: np.ndarray
    X: np.ndarray
    edges: np.ndarray
    district: np.ndarray
    region: np.ndarray
    rule: np.ndarray
    y: np.ndarray | None = None
    admin: np.ndarray | None = None
    reliable: np.ndarray | None = None
    feature_names: list = field(default_factory=list)

    @property
    def n(self) -> int: return len(self.ids)
    @property
    def n_districts(self) -> int: return int(self.district.max()) + 1
    @property
    def n_regions(self) -> int: return int(self.region.max()) + 1
    @property
    def enumerated(self) -> np.ndarray:
        """1 if the register census recorded at least one establishment in the ward."""
        return (self.y > 0).astype(float)
    def totals(self) -> np.ndarray:
        """District totals T_d."""
        return np.bincount(self.district, weights=self.y, minlength=self.n_districts)
    def coverage_counts(self) -> np.ndarray:
        """Number of enumerated wards per district K_d."""
        return np.bincount(self.district, weights=self.enumerated, minlength=self.n_districts)
    def district_region(self) -> np.ndarray:
        r = np.zeros(self.n_districts, int); r[self.district] = self.region; return r
    def scoring_wards(self) -> np.ndarray:
        """Indices of wards in reliable districts (the paper's scoring set)."""
        return np.where(self.reliable[self.district])[0]

    def mean_adjacency(self) -> torch.Tensor:
        """Row-normalised adjacency: (A h)_i = mean of h over the neighbours of i (zero for isolated wards)."""
        e = np.concatenate([self.edges, self.edges[::-1]], 1)
        deg = np.bincount(e[0], minlength=self.n).astype(np.float32)
        return torch.sparse_coo_tensor(torch.tensor(e), torch.tensor(1 / np.maximum(deg[e[0]], 1)), (self.n, self.n)).coalesce()


def standardise(x: np.ndarray) -> np.ndarray:
    x = x.astype(np.float32); return (x - x.mean(0)) / (x.std(0) + 1e-6)


def load_tanzania(data_dir: str = 'data', threshold: float = 0.95, features=FEATURES) -> WardData:
    """Load the Tanzanian wards: public features and graph from `data_dir`, counts from `data_dir/nbs` if present.

    Without the licensed NBS files the returned object has y=None and can be used for prediction only.
    `threshold` is the minimum share of a district's records linked to wards for the district to count as reliable.
    """
    F = pd.read_csv(os.path.join(data_dir, 'ward_features.csv'))
    E = pd.read_csv(os.path.join(data_dir, 'ward_edges.csv'))
    idx = {g: i for i, g in enumerate(F.GID_3)}
    edges = np.array([[idx[a], idx[b]] for a, b in zip(E.a, E.b)]).T
    d = WardData(ids=F.GID_3.values, X=standardise(F[features].values), edges=edges,
                 district=pd.factorize(F.GID_2)[0], region=pd.factorize(F.GID_1)[0],
                 rule=np.sqrt(F.viirs23.clip(lower=0).values * F.bld_t50_23.values), feature_names=list(features))
    cfile = os.path.join(data_dir, 'nbs', 'ward_register_counts.csv'); qfile = os.path.join(data_dir, 'nbs', 'district_linkage_quality.csv')
    if os.path.exists(cfile) and os.path.exists(qfile):
        C = F[['GID_3', 'GID_2']].merge(pd.read_csv(cfile), on='GID_3', how='left').fillna({'n': 0, 'new_admin': 0})
        d.admin = C.new_admin.values.astype(float)
        d.y = (C.n - C.new_admin).clip(lower=0).values.astype(float)
        q = pd.read_csv(qfile).set_index('gid_2').linked_share
        share = F.GID_2.map(q).fillna(1.0).values
        has = pd.Series(C.n.values).groupby(d.district).transform('sum').values > 0
        ok_ward = (share >= threshold) & has
        rel = np.zeros(d.n_districts, bool); rel[np.unique(d.district[ok_ward])] = True
        rel &= np.bincount(d.district, weights=C.n.values, minlength=d.n_districts) > 0
        d.reliable = rel
    return d


def make_synthetic(n_regions: int = 12, districts_per_region: int = 6, wards_per_district: int = 20, seed: int = 0,
                   n_features: int = 8) -> WardData:
    """Simulate a register with the structure CARTA assumes: wards on a grid, spatially smooth features, a hurdle
    count process (coverage and intensity both depend on the ward and its neighbours) and administrative records that
    also exist in some wards the census missed. Coverage depends mainly on the neighbourhood and intensity on the ward
    itself; the satellite rule sees only the ward's own 'light' (feature 0). Used by the demo and the tests to check that
    the code runs and recovers a known mechanism; it says nothing about performance on real registers."""
    rng = np.random.default_rng(seed)
    nd = n_regions * districts_per_region; n = nd * wards_per_district
    side = int(np.ceil(np.sqrt(n))); xy = np.array([(i // side, i % side) for i in range(n)])
    # contiguous districts: bands of 4 grid rows, cut along the columns into equal blocks
    order = np.lexsort((xy[:, 1], xy[:, 0] // 4)); district = np.empty(n, int)
    district[order] = np.repeat(np.arange(nd), wards_per_district)
    region = district // districts_per_region
    edges = [(i, j) for i in range(n) for j in (i + 1, i + side) if j < n and (j != i + 1 or (i + 1) % side)]
    edges = np.array(edges).T
    A = np.zeros((n, n), np.float32); A[edges[0], edges[1]] = 1; A = A + A.T; A /= np.maximum(A.sum(1, keepdims=True), 1)
    z = rng.normal(size=(n, n_features)).astype(np.float32)
    for _ in range(3): z = 0.5 * z + 0.5 * A @ z          # spatial smoothing
    X = standardise(z); ctx = A @ X
    # coverage follows the neighbourhood (enumerators work outward from busy centres); intensity follows the ward itself
    lin_pi = 1.0 * X[:, 0] + 2.0 * ctx[:, 0] + 1.2 * ctx[:, 1] - 0.8 * X[:, 2] * ctx[:, 0]
    pi = 1 / (1 + np.exp(-(lin_pi - 0.2)))
    mu = 1 + np.exp(2.0 + 0.8 * X[:, 0] + 0.5 * ctx[:, 3] + 0.4 * X[:, 4])
    e = rng.random(n) < pi
    y = np.where(e, 1 + rng.negative_binomial(2, 2 / (2 + mu - 1)), 0).astype(float)
    activity = mu * (0.5 + pi)
    admin = rng.poisson(0.03 * activity * np.where(e, 1, 0.6)).astype(float)
    rule = np.exp(0.9 * X[:, 0] + 0.2 * rng.normal(size=n))
    return WardData(ids=np.array([f'W{i:05d}' for i in range(n)]), X=X, edges=edges, district=district, region=region,
                    rule=rule, y=y, admin=admin, reliable=np.bincount(district, weights=y, minlength=nd) > 0,
                    feature_names=[f'x{k}' for k in range(n_features)])
