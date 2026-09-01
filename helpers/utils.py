import itertools
from typing import Tuple

import numpy as np
import pygmtools as pygm
from scipy.spatial import Delaunay, QhullError

pygm.set_backend('pytorch') 


def build_graphs(P_np: np.ndarray, n: int, n_pad: int = None, edge_pad: int = None, stg: str = 'fc', sym: bool = True,
                 thre: int = 0) -> Tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """
    Build graph matrix, taken from Wang et al.
    """
    assert stg in ('fc', 'tri', 'near'), 'No strategy named {} found.'.format(stg)

    if stg == 'tri':
        A = delaunay_triangulate(P_np[0:n, :])
    elif stg == 'near':
        A = fully_connect(P_np[0:n, :], thre=thre)
    else:
        A = fully_connect(P_np[0:n, :])
    edge_num = int(np.sum(A, axis=(0, 1)))
    assert n > 0 and edge_num > 0, 'Error in n = {} and edge_num = {}'.format(n, edge_num)

    if n_pad is None:
        n_pad = n
    if edge_pad is None:
        edge_pad = edge_num
    assert n_pad >= n
    assert edge_pad >= edge_num

    G = np.zeros((n_pad, edge_pad), dtype=np.float32)
    H = np.zeros((n_pad, edge_pad), dtype=np.float32)
    edge_idx = 0
    for i in range(n):
        range_j = range(n) if sym else range(i, n)
        for j in range_j:
            if A[i, j] == 1:
                G[i, edge_idx] = 1
                H[j, edge_idx] = 1
                edge_idx += 1

    return A, G, H, edge_num


def delaunay_triangulate(P: np.ndarray) -> np.ndarray:
    r"""
    Perform Delaunay triangulation on point set P (From Wang. et al)
    """
    n = P.shape[0]
    if n < 4:  
        return fully_connect(P)
    try:
        d = Delaunay(P)
        A = np.zeros((n, n))
        for simplex in d.simplices:
            for pair in itertools.combinations(simplex, 2):
                A[pair] = 1
                A[pair[::-1]] = 1  
        return A
    except QhullError:
        return fully_connect(P)


def fully_connect(P: np.ndarray, thre=None) -> np.ndarray:
    r"""
    Return the adjacency matrix of a fully-connected graph.
    """
    n = P.shape[0]
    A = np.ones((n, n)) - np.eye(n)
    if thre is not None:
        for i in range(n):
            for j in range(i):
                if np.linalg.norm(P[i] - P[j]) > thre:
                    A[i, j] = 0
                    A[j, i] = 0
    return A


def make_grids(start, stop, num) -> np.ndarray:
    length = np.prod(num)
    P = np.zeros((length, len(num)), dtype=np.float32)
    assert len(start) == len(stop) == len(num)
    for i, (begin, end, n) in enumerate(zip(start, stop, num)):
        g = np.linspace(begin, end, n + 1)
        g -= (g[1] - g[0]) / 2
        g = g[1:]
        P[:, i] = np.reshape(np.repeat([g], length / n, axis=i), length)
    return P
