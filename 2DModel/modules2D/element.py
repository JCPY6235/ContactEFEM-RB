"""
Bloc de souplesse S_e = INT_e N_P^T C^-1 N_P dx (7 x 7) et S global.
"""

import numpy as np
import scipy.sparse as sp

from .shapes import N_P, NDOF_P, TRI_BARY, TRI_W


def block_S(mesh, iel, Cinv):
    """Bloc S_e du triangle iel, quadrature à 3 points."""
    X = mesh.nodes[mesh.elements[iel]]      # (3, 2) sommets
    area = mesh.area(iel)

    S = np.zeros((NDOF_P, NDOF_P))
    for k in range(3):
        x = TRI_BARY[k] @ X                 # point de quadrature
        NP = N_P(x - X[0])
        S += TRI_W[k] * area * (NP.T @ Cinv @ NP)
    return S


def assemble_S(mesh, Cinv):
    """S global (nz, nz) : les blocs S_e sur la diagonale."""
    blocks = []
    for iel in range(mesh.n_elements):
        blocks.append(block_S(mesh, iel, Cinv))
    return sp.block_diag(blocks, format="csr")


def stress_at(mesh, iel, q, x):
    """sig_v = [s11, s22, s12] au point x du triangle iel (q : 7 ddl)."""
    x0 = mesh.nodes[mesh.elements[iel][0]]
    return N_P(x - x0) @ q
