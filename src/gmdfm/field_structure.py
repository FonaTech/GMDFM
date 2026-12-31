"""Flat site storage, sparse product lattices, explicit topology and rank-free operators."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from math import prod

import numpy as np
from scipy import sparse


def posint(n):
    return type(n) is int and n >= 1


def weight(q):
    if type(q) not in (int, float) or not np.isfinite(q) or q <= 0:
        raise ValueError("Positive finite edge weights required")
    return float(q)


@dataclass
class Layout:
    rank: int
    size: int
    shape: tuple
    kind: str
    adjacency: sparse.csr_matrix
    labels: tuple

    def apply(self, x):
        a = np.asarray(x)
        if a.shape[-1] != self.size:
            raise ValueError("Wrong number of nodes")
        flat = a.reshape(-1, self.size)
        return (self.adjacency @ flat.T).T.reshape(a.shape)

    def contrast(self, x):
        return self.apply(x) - x

    def permute(self, order):
        p = np.asarray(order)
        if (
            p.shape != (self.size,)
            or p.dtype.kind not in "iu"
            or not np.array_equal(np.sort(p), np.arange(self.size))
        ):
            raise ValueError("Not a permutation")
        return Layout(
            self.rank,
            self.size,
            self.shape,
            self.kind,
            self.adjacency[p][:, p].tocsr(),
            self.labels,
        )

    def isolated(self):
        return Layout(
            self.rank,
            self.size,
            self.shape,
            self.kind,
            sparse.eye(self.size, format="csr"),
            self.labels,
        )

    def identity(self):
        a = self.adjacency.copy()
        a.sort_indices()
        h = hashlib.sha256(str((self.rank, self.size, self.shape, self.kind)).encode())
        for v in (a.indptr, a.indices, a.data):
            h.update(v.tobytes())
        return h.hexdigest()


def normalize(a):
    a = sparse.csr_matrix(a, dtype=float)
    a.sum_duplicates()
    a.eliminate_zeros()
    a.sort_indices()
    if not np.isfinite(a.data).all() or (a.data < 0).any():
        raise ValueError("Nonfinite geometry")
    a.shape[0]
    den = np.asarray(a.sum(axis=1)).ravel()
    if not np.isfinite(den).all():
        raise ValueError("Overflow")
    mask = den == 0
    if np.any(mask):
        a = a + sparse.diags(mask.astype(float))
        den[mask] = 1.0
    return (sparse.diags(1.0 / den) @ a).tocsr()


def grid(shape, forms=None, weights=None, names=None):
    shape = tuple(shape)
    forms = list(forms if forms is not None else ["line"] * len(shape))
    weights = list(weights if weights is not None else [1.0] * len(shape))
    names = tuple(names if names is not None else [f"axis_{i}" for i in range(len(shape))])
    if not (len(names) == len(forms) == len(weights) == len(shape)) or len(set(names)) != len(
        names
    ):
        raise ValueError("One unique name, topology and weight per axis required")
    return dict(
        kind="grid",
        axes=[
            dict(name=k, size=n, links=t, weight=w)
            for k, n, t, w in zip(names, shape, forms, weights)
        ],
    )


def explicit(n, edges):
    rows = []
    cols = []
    vals = []
    unique = set()
    for ed in edges:
        if len(ed) not in (2, 3):
            raise ValueError("Define each undirected edge once as [i,j,w]")
        i, j = ed[:2]
        w = weight(ed[2]) if len(ed) == 3 else 1.0
        if type(i) is not int or type(j) is not int or min(i, j) < 0 or max(i, j) >= n or i == j:
            raise ValueError("Bad node index or self-edge")
        key = (min(i, j), max(i, j))
        if key in unique:
            raise ValueError("Duplicate edge")
        unique.add(key)
        rows.extend([i, j])
        cols.extend([j, i])
        vals.extend([w, w])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n, n), dtype=float)


def compile_layout(spec, max_sites=100_000, max_entries=3_000_000):
    if not isinstance(spec, dict):
        raise ValueError("Provide a layout specification")
    kind = spec["kind"]
    if kind == "graph":
        points = np.array(spec["coordinates"], dtype="float64")
        if points.ndim != 2 or not np.isfinite(points).all() or min(points.shape) < 1:
            raise ValueError("Bad coordinates")
        n, d = points.shape
        if n > max_sites or len(spec["edges"]) * 2 > max_entries:
            raise ValueError("Sparse layout exceeds this runner budget")
        labels = tuple(spec.get("axis_names", [f"x{i}" for i in range(d)]))
        if len(labels) != d or len(set(labels)) != d:
            raise ValueError("Bad coordinate labels")
        w = explicit(n, spec["edges"])
        return Layout(d, n, (n,), kind, normalize(w), labels)
    if kind != "grid":
        raise ValueError("Use grid or graph")
    axes = spec["axes"]
    shape = tuple(a["size"] for a in axes)
    labels = tuple(a["name"] for a in axes)
    if (
        not all(posint(m) for m in shape)
        or not all(isinstance(k, str) and k.strip() for k in labels)
        or len(set(labels)) != len(labels)
    ):
        raise ValueError("Distinct names and positive axis lengths required")
    n = prod(shape)
    if n > max_sites:
        raise ValueError(
            "Dense product exceeds this runner budget. Use active nodes and explicit edges."
        )
    w = sparse.csr_matrix((n, n), dtype="float64")
    for i, axis in enumerate(axes):
        r = shape[i]
        rule = axis["links"]
        m = weight(axis.get("weight", 1.0))
        if rule not in ("line", "ring", "independent", "explicit"):
            raise ValueError("Unknown axis links")
        if rule == "independent" or (r == 1 and rule != "explicit"):
            continue
        if rule == "explicit":
            part = explicit(r, axis["edges"])
        else:
            tmp = [[k, k + 1] for k in range(r - 1)]
            if rule == "ring" and r > 2:
                tmp.append([r - 1, 0])
            part = explicit(r, tmp)
        if w.nnz + int(part.nnz) * (n // r) > max_entries:
            raise ValueError("Edge budget exceeded")
        left = sparse.eye(prod(shape[:i]), format="csr")
        right = sparse.eye(prod(shape[i + 1 :]), format="csr")
        w = w + sparse.kron(left, sparse.kron(part * m, right, format="csr"), format="csr")
    return Layout(len(shape), n, shape, kind, normalize(w), labels)


def coords_graph(points, k=4):
    from scipy.spatial import cKDTree

    x = np.asarray(points, dtype="float64")
    if x.ndim != 2 or not posint(k) or len(x) <= k or len(np.unique(x, axis=0)) != len(x):
        raise ValueError("Need unique coordinates and a smaller neighbour count")
    dist, index = cKDTree(x).query(x, k=k + 1)
    edges = {}
    for i in range(len(x)):
        for j, d in zip(index[i, 1:], dist[i, 1:]):
            edges[tuple(sorted([int(i), int(j)]))] = 1.0 / max(float(d), 1.0e-8)
    return dict(
        kind="graph",
        coordinates=x.tolist(),
        edges=[[i, j, w] for (i, j), w in sorted(edges.items())],
    )
