"""
Bases de sigma (Voigt [s11, s22, s12], div = 0) et de u, points de quadrature.

sigma est évaluée en coordonnées physiques translatées au sommet 0 de
l'élément : coor = x - x_sommet0.
"""

import numpy as np

NDOF_P = 7      # ddl de sigma par triangle
NDOF_U = 4      # ddl de u par arête : (u_x, u_y) aux 2 noeuds


# ---------------------------------------------------------------------------
#  Quadrature
# ---------------------------------------------------------------------------
# Segment : Gauss à 2 points sur [0, 1], poids en fraction de la longueur.
SEG_T = [0.5 - np.sqrt(3.0) / 6.0, 0.5 + np.sqrt(3.0) / 6.0]
SEG_W = [0.5, 0.5]

# Triangle : 3 points intérieurs, en coordonnées barycentriques, poids en
# fraction de l'aire.
TRI_BARY = np.array([[2.0 / 3.0, 1.0 / 6.0, 1.0 / 6.0],
                     [1.0 / 6.0, 2.0 / 3.0, 1.0 / 6.0],
                     [1.0 / 6.0, 1.0 / 6.0, 2.0 / 3.0]])
TRI_W = [1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0]


# ---------------------------------------------------------------------------
#  sigma : base symétrique à divergence nulle
# ---------------------------------------------------------------------------
def N_P(coor):
    """
    sig_v = N_P(coor) @ q,  N_P de taille (3, 7).

    s11, s22, s12 affines donnent 9 coefficients ; div(sigma) = 0 donne 2
    équations :

        ds11/dx + ds12/dy = 0
        ds12/dx + ds22/dy = 0

    On garde 7 ddl en exprimant s12 avec les coefficients de s11 et s22 :

        s11 = q0 + q1 x + q2 y
        s22 = q3 + q4 x + q5 y
        s12 = q6 - q5 x - q1 y
    """
    x, y = coor[0], coor[1]
    N = np.zeros((3, NDOF_P))
    N[0, 0] = 1.0
    N[0, 1] = x
    N[0, 2] = y
    N[1, 3] = 1.0
    N[1, 4] = x
    N[1, 5] = y
    N[2, 6] = 1.0
    N[2, 5] = -x
    N[2, 1] = -y
    return N


# ---------------------------------------------------------------------------
#  u : linéaire sur l'arête
# ---------------------------------------------------------------------------
def N_u(t):
    """
    u(t) = N_u(t) @ q_u,  N_u de taille (2, 4),  t dans [0, 1].

    t = 0 au premier noeud de l'arête (mesh.edges[ied][0]), t = 1 au second.
    Rangement par noeud :
    q_u = [u_x(noeud 0), u_y(noeud 0), u_x(noeud 1), u_y(noeud 1)].
    """
    phi0 = 1.0 - t
    phi1 = t
    return np.array([[phi0, 0.0, phi1, 0.0],
                     [0.0, phi0, 0.0, phi1]])


# ---------------------------------------------------------------------------
#  Traction : sigma n = T(n) @ sig_v
# ---------------------------------------------------------------------------
def traction_operator(n):
    """
    (sigma n)_x = s11 n_x + s12 n_y
    (sigma n)_y = s12 n_x + s22 n_y
    """
    return np.array([[n[0], 0.0, n[1]],
                     [0.0, n[1], n[0]]])
