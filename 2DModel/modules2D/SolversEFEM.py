"""
Résolution du problème discret avec cvxopt, inconnues x = (z, lambda) :

    min  1/2 z^T S z - mu c^T z - d_h^T lambda
    s.c. B z + C lambda = F,   lambda <= 0

solve_qp   : forme QP   (cvxopt.solvers.qp)
solve_socp : forme SOCP (cvxopt.solvers.conelp), 1/2 z^T S z <= t
Le multiplicateur de l'équilibre donne les déplacements d'arête U = -y.
tol : abstol = reltol = feastol de cvxopt (1e-9 ; à 1e-11 le SOCP ne converge plus).
"""

import numpy as np
import scipy.sparse as sp
import scipy.linalg as la
from cvxopt import matrix, spmatrix, solvers


def to_cvx(M):
    """Matrice creuse scipy -> spmatrix cvxopt."""
    M = sp.coo_matrix(M)
    return spmatrix(M.data.tolist(), M.row.tolist(), M.col.tolist(), M.shape)


def solve_qp(S, B, C, F, c, d_h, mu, tol=1e-9, verbose=True):
    """
    P = [[S, 0], [0, 0]],  q = (-mu c, -d_h)
    A = [B  C],            b = F
    G = [0  I],            h = 0        (lambda <= 0)

    Retourne z, lam, U, statut.
    """
    nz = S.shape[0]
    nl = C.shape[1]

    P = sp.block_diag([S, sp.csr_matrix((nl, nl))])
    q = np.concatenate([-mu * c, -d_h])
    A = sp.hstack([B, C])
    G = sp.hstack([sp.csr_matrix((nl, nz)), sp.eye(nl)])
    h = np.zeros(nl)

    solvers.options["show_progress"] = verbose
    solvers.options["abstol"] = tol
    solvers.options["reltol"] = tol
    solvers.options["feastol"] = tol
    sol = solvers.qp(to_cvx(P), matrix(q), to_cvx(G), matrix(h),
                     to_cvx(A), matrix(F))

    x = np.array(sol["x"]).ravel()
    z = x[:nz]
    lam = x[nz:]
    U = -np.array(sol["y"]).ravel()
    return z, lam, U, sol["status"]


def solve_socp(S, B, C, F, c, d_h, mu, tol=1e-9, verbose=False):
    """
    Variables x = (z, lambda, t), S = L L^T (Cholesky bloc par bloc) :

        min  t - mu c^T z - d_h^T lambda
        s.c. B z + C lambda = F
             lambda <= 0
             ||(t - 1, sqrt2 L^T z)|| <= t + 1     (<=> 1/2 z^T S z <= t)

    Retourne z, lam, U, statut.
    """
    nz = S.shape[0]
    nl = C.shape[1]
    nca = B.shape[0]

    # L^T bloc par bloc (blocs 7 x 7 sur la diagonale de S)
    blocks = []
    for k in range(0, nz, 7):
        Sk = S[k:k + 7, k:k + 7].toarray()
        blocks.append(la.cholesky(Sk))          # triangulaire sup = L^T
    LT = sp.block_diag(blocks)

    cost = np.concatenate([-mu * c, -d_h, [1.0]])
    A = sp.hstack([B, C, sp.csr_matrix((nca, 1))])

    # cône linéaire : lambda <= 0
    G_lin  = sp.hstack([sp.csr_matrix((nl, nz)), sp.eye(nl),
                       sp.csr_matrix((nl, 1))])
    # cône du second ordre : h - G x = (t + 1, t - 1, sqrt2 L^T z)
    e_t = sp.hstack([sp.csr_matrix((1, nz + nl)), sp.csr_matrix([[-1.0]])])
    G_soc = sp.vstack([e_t, e_t,
                       sp.hstack([-np.sqrt(2.0) * LT,
                                  sp.csr_matrix((nz, nl + 1))])])
    G = sp.vstack([G_lin, G_soc])
    h = np.concatenate([np.zeros(nl), [1.0, -1.0], np.zeros(nz)])
    dims = {"l": nl, "q": [nz + 2], "s": []}

    solvers.options["show_progress"] = verbose
    solvers.options["abstol"] = tol
    solvers.options["reltol"] = tol
    solvers.options["feastol"] = tol
    sol = solvers.conelp(matrix(cost), to_cvx(G), matrix(h), dims,
                         to_cvx(A), matrix(F))

    x = np.array(sol["x"]).ravel()
    z = x[:nz]
    lam = x[nz:nz + nl]
    U = -np.array(sol["y"]).ravel()
    return z, lam, U, sol["status"]

def complementary_energy(S, c, d_h, mu, z, lam):
    """Pi^c = 1/2 z^T S z - mu c^T z - d_h^T lambda."""
    return 0.5 * z @ (S @ z) - mu * c @ z - d_h @ lam


def check_kkt(S, B, C, F, c, d_h, mu, z, lam, U):
    """
    Résidus des conditions d'optimalité :
        équilibre       B z + C lambda = F
        compatibilité   S z - B^T U = mu c
        jeu             g_h = d_h + C^T U >= 0,  lambda <= 0,  lambda^T g_h = 0
    """
    g = d_h + C.T @ U
    res = {}
    res["equilibre"] = np.linalg.norm(B @ z + C @ lam - F)
    res["compatibilite"] = np.linalg.norm(S @ z - B.T @ U - mu * c)
    #res["max lambda"] = lam.max()
    #res["min g_h"] = g.min()
    res["lambda^T g_h"] = lam @ g
    return res, g
