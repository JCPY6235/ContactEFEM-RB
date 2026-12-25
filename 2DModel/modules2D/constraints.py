"""
Équilibre aux arêtes B z + C lambda = F, terme de Dirichlet c, opérateur de
contact C, jeu initial d_h, masse M_c, cône G, h.

Sur chaque arête libre, contre les fonctions de N_u :
    INT N_u^T (sigma n) ds - INT N_u^T lambda nu ds = INT N_u^T tbar ds
Direction de contact nu (voir contact_direction) : verticale par défaut,
nu = (0, -1) sur l'arête haute, (0, +1) sur l'arête basse ; le jeu d est
mesuré dans la même direction.
"""

import numpy as np
import scipy.sparse as sp

from .dofs import DIRICHLET, NEUMANN
from .shapes import N_P, N_u, traction_operator, NDOF_P, NDOF_U, SEG_T, SEG_W


def edge_block(mesh, ied, iel):
    """
    Bloc (4, 7) de l'arête ied vue du triangle iel :

        B_e = INT N_u^T T(n) N_P ds
    """
    n = mesh.outward_normal(ied, iel)
    T = traction_operator(n)
    L = mesh.edge_length(ied)
    a, b = mesh.nodes[mesh.edges[ied]]
    x0 = mesh.nodes[mesh.elements[iel][0]]

    Be = np.zeros((NDOF_U, NDOF_P))
    for k in range(2):
        t = SEG_T[k]
        x = (1.0 - t) * a + t * b
        Be += SEG_W[k] * L * (N_u(t).T @ T @ N_P(x - x0))
    return Be


def build_equilibrium(mesh, dm, u_D=None, traction=None):
    """
    Assemble B (nca, nz), F (nca,) et c (nz,).

    INT_GammaD (sigma n) . u_D ds = c^T z  (terme - mu c^T z de l'énergie)

    u_D(tag, x)         : déplacement imposé au point x d'un bord de Dirichlet
                          (None : encastrement)
    traction(tag, x, n) : traction imposée sur un bord de Neumann
                          (None : bord libre)
    """
    B = sp.lil_matrix((dm.nca, dm.nz))
    F = np.zeros(dm.nca)
    c = np.zeros(dm.nz)

    for ied in range(mesh.n_edges):
        tag = mesh.edge_tag[ied]
        p, q = mesh.edges[ied]

        for iel in mesh.edge_elements[ied]:
            if iel < 0:
                continue
            Be = edge_block(mesh, ied, iel)
            cols = dm.sigma_dofs(iel)

            if dm.kind[ied] == DIRICHLET:
                # u_D aux deux noeuds, rangé comme q_u
                q_u = np.zeros(NDOF_U)
                if u_D is not None:
                    up = u_D(tag, mesh.nodes[p])
                    uq = u_D(tag, mesh.nodes[q])
                    q_u = np.array([up[0], up[1], uq[0], uq[1]])
                c[cols] += Be.T @ q_u
            else:
                rows = dm.u_dofs(ied)
                for i in range(NDOF_U):
                    for j in range(NDOF_P):
                        B[rows[i], cols[j]] += Be[i, j]

        # chargement de Neumann : F = INT N_u^T tbar ds
        if dm.kind[ied] == NEUMANN and traction is not None:
            iel = mesh.edge_elements[ied, 0]
            n = mesh.outward_normal(ied, iel)
            L = mesh.edge_length(ied)
            a_, b_ = mesh.nodes[mesh.edges[ied]]
            for k in range(2):
                t = SEG_T[k]
                x = (1.0 - t) * a_ + t * b_
                F[dm.u_dofs(ied)] += SEG_W[k] * L * (N_u(t).T @ traction(tag, x, n))

    return B.tocsr(), F, c


def contact_index(mesh, dm):
    """
    Dictionnaires utiles au contact :
        index_up[v]        : position du noeud haut v dans la liste des noeuds
                             de contact (indice de lambda)
        edge_number[(p,q)] : numéro de l'arête de sommets p < q
    """
    index_up = {}
    for i in range(dm.nc):
        index_up[dm.up_nodes[i]] = i

    edge_number = {}
    for ied in range(mesh.n_edges):
        p, q = mesh.edges[ied]
        edge_number[(min(p, q), max(p, q))] = ied
    return index_up, edge_number


def contact_direction(mesh, e_up, e_low, direction):
    """
    Directions de contact (nu_up, nu_low) sur une paire d'arêtes :

        "vertical"   : nu_up = (0, -1),        nu_low = (0, +1)
        "normale"    : nu_up = n_up,           nu_low = n_low
        "maitre"     : nu_up = n_up,           nu_low = -n_up
        "symetrique" : nu_up = nbar,           nu_low = -nbar,
                       nbar = (n_up - n_low) / |n_up - n_low|

    n_up, n_low : normales sortantes des deux arêtes.
    """
    n_up = mesh.outward_normal(e_up, mesh.edge_elements[e_up, 0])
    n_low = mesh.outward_normal(e_low, mesh.edge_elements[e_low, 0])

    if direction == "vertical":
        nu_up = np.array([0.0, -1.0])
        nu_low = np.array([0.0, 1.0])
    elif direction == "normale":
        nu_up = n_up
        nu_low = n_low
    elif direction == "maitre":
        nu_up = n_up
        nu_low = -n_up
    elif direction == "symetrique":
        nbar = (n_up - n_low) / np.linalg.norm(n_up - n_low)
        nu_up = nbar
        nu_low = -nbar
    else:
        raise ValueError("direction inconnue : " + str(direction))
    return nu_up, nu_low


def contact_pair(mesh, dm, e_up, index_up, edge_number):
    """
    Pour une arête haute e_up = (a, b) : positions ia, ib de a et b dans la
    liste des noeuds de contact, arête basse appariée e_low, et sens de
    parcours de e_low par rapport à e_up.
    """
    a, b = mesh.edges[e_up]
    ia = index_up[a]
    ib = index_up[b]
    la = dm.low_nodes[ia]
    lb = dm.low_nodes[ib]
    e_low = edge_number[(min(la, lb), max(la, lb))]
    same_direction = (mesh.edges[e_low][0] == la)
    return ia, ib, e_low, same_direction


def contact_operator(mesh, dm, direction="vertical"):
    """
    Assemble C (nca, nc), arête de contact par arête.

    Pour une arête haute (a, b) : ia, ib sont les positions de a et b dans la
    liste des noeuds de contact ; l'arête basse appariée joint low[ia] et
    low[ib]. Les intégrales sont prises sur l'arête haute.

    direction : "vertical", "normale", "maitre" ou "symetrique"
                (voir contact_direction)
    """
    index_up, edge_number = contact_index(mesh, dm)
    C = sp.lil_matrix((dm.nca, dm.nc))

    for e_up in range(mesh.n_edges):
        if mesh.edge_tag[e_up] != dm.tag_up:
            continue

        ia, ib, e_low, same_direction = contact_pair(mesh, dm, e_up,
                                                     index_up, edge_number)
        rows_up = dm.u_dofs(e_up)
        rows_low = dm.u_dofs(e_low)
        L = mesh.edge_length(e_up)

        # direction de contact sur chaque arête
        nu_up, nu_low = contact_direction(mesh, e_up, e_low, direction)

        for k in range(2):
            t = SEG_T[k]
            w = SEG_W[k] * L
            if same_direction:
                t_low = t
            else:
                t_low = 1.0 - t
            Nnu_up = N_u(t).T @ nu_up          # N_u^T nu sur l'arête haute (4,)
            Nnu_low = N_u(t_low).T @ nu_low    # N_u^T nu sur l'arête basse (4,)
            phi = [1.0 - t, t]                 # phi_ia et phi_ib au point de Gauss

            for j, i in [(0, ia), (1, ib)]:
                for r in range(NDOF_U):
                    # C = - INT N_u^T nu phi_i
                    C[rows_up[r], i] -= w * phi[j] * Nnu_up[r]
                    C[rows_low[r], i] -= w * phi[j] * Nnu_low[r]

    return C.tocsr()


def contact_trace(mesh, dm, z, direction="vertical"):
    """
    Trace de sigma_h sur le bord de contact, projetée sur la direction de
    contact nu de chaque arête (même choix que dans contact_operator) :

        (sigma_h n) . nu   aux noeuds de contact, moyenné sur les arêtes
                           (haut et bas) qui touchent le noeud

    Doit redonner lambda.  direction : "vertical", "normale", "maitre" ou
    "symetrique".
    """
    index_up, edge_number = contact_index(mesh, dm)

    # position de chaque noeud de contact dans lambda (haut et bas)
    index = {}
    for i in range(dm.nc):
        index[dm.up_nodes[i]] = i
        index[dm.low_nodes[i]] = i

    trace = np.zeros(dm.nc)
    count = np.zeros(dm.nc)
    for e_up in range(mesh.n_edges):
        if mesh.edge_tag[e_up] != dm.tag_up:
            continue

        # arête basse appariée et directions de contact de la paire
        ia, ib, e_low, _ = contact_pair(mesh, dm, e_up,
                                                     index_up, edge_number)
        nu_up, nu_low = contact_direction(mesh, e_up, e_low, direction)

        for ied, nu in [(e_up, nu_up), (e_low, nu_low)]:
            iel = mesh.edge_elements[ied, 0]      # arête de bord : un seul triangle
            T = traction_operator(mesh.outward_normal(ied, iel))
            x0 = mesh.nodes[mesh.elements[iel][0]]
            zK = z[dm.sigma_dofs(iel)]

            for v in mesh.edges[ied]:
                x = mesh.nodes[v]
                sn = T @ N_P(x - x0) @ zK       
                trace[index[v]] += sn @ nu
                count[index[v]] += 1
    trace = trace / count
    return trace


def build_initial_gap(mesh, dm, direction="vertical"):
    """
    Vecteur d_h (nc,) du terme de jeu :  INT_Gammac lambda_h d ds = d_h^T lambda.

    Sur chaque paire d'arêtes, le jeu est mesuré le long de -nu_up (la même
    direction que dans C) :

        d(t) = (x_up(t) - x_low(t)) . (-nu_up),   (d_h)_i = INT phi_i d ds

    x_up(t), x_low(t) : points des deux arêtes au même paramètre t.
    En "vertical", d = y_up - y_low et on retrouve d_h = M_c d.
    En "normale", nu_low n'est pas -nu_up : on garde -nu_up par convention.
    """
    index_up, edge_number = contact_index(mesh, dm)
    d_h = np.zeros(dm.nc)

    for e_up in range(mesh.n_edges):
        if mesh.edge_tag[e_up] != dm.tag_up:
            continue

        ia, ib, e_low, same_direction = contact_pair(mesh, dm, e_up,
                                                     index_up, edge_number)
        nu_up, nu_low = contact_direction(mesh, e_up, e_low, direction)
        L = mesh.edge_length(e_up)

        # extrémités des deux arêtes, rangées dans le même ordre (ia, ib)
        xa_up = mesh.nodes[dm.up_nodes[ia]]
        xb_up = mesh.nodes[dm.up_nodes[ib]]
        xa_low = mesh.nodes[dm.low_nodes[ia]]
        xb_low = mesh.nodes[dm.low_nodes[ib]]

        for k in range(2):
            t = SEG_T[k]
            w = SEG_W[k] * L
            x_up = (1.0 - t) * xa_up + t * xb_up
            x_low = (1.0 - t) * xa_low + t * xb_low
            d = (x_up - x_low) @ (-nu_up)
            d_h[ia] += w * (1.0 - t) * d
            d_h[ib] += w * t * d
    return d_h


def contact_mass(mesh, dm):
    """
    Matrice de masse M_c (nc, nc) de Gamma_c, assemblée à partir de
    M_e = |e|/6 [[2, 1], [1, 2]] sur les arêtes hautes.
    """
    index_up, edge_number = contact_index(mesh, dm)
    Mc = np.zeros((dm.nc, dm.nc))
    for e_up in range(mesh.n_edges):
        if mesh.edge_tag[e_up] != dm.tag_up:
            continue
        a, b = mesh.edges[e_up]
        ia = index_up[a]
        ib = index_up[b]
        Me = mesh.edge_length(e_up) / 6.0 * np.array([[2.0, 1.0], [1.0, 2.0]])
        Mc[ia, ia] += Me[0, 0]
        Mc[ia, ib] += Me[0, 1]
        Mc[ib, ia] += Me[1, 0]
        Mc[ib, ib] += Me[1, 1]
    return Mc


def contact_cone(mesh, up_nodes, low_nodes):
    """
    Cône de contact de la formulation en déplacement (u nodal, 2 ddl par noeud) :

        (G u)_i = u_y(low_i) - u_y(up_i) <= h_i,    h_i = y(up_i) - y(low_i)
    """
    nc = len(up_nodes)
    G = np.zeros((nc, 2 * mesh.n_nodes))
    h = np.zeros(nc)
    for i in range(nc):
        G[i, 2 * up_nodes[i] + 1] = -1.0
        G[i, 2 * low_nodes[i] + 1] = 1.0
        h[i] = mesh.nodes[up_nodes[i], 1] - mesh.nodes[low_nodes[i], 1]
    return G, h


def check_contact_operator(mesh, dm, C, G):
    """
    Contrôle de C : pour un champ nodal continu u_n, interpolé sur les
    arêtes, on doit avoir C^T u = - M_c G u_n. Renvoie l'écart relatif.
    """
    un = np.random.default_rng(0).standard_normal(2 * mesh.n_nodes)
    u = np.zeros(dm.nca)
    for ied in range(mesh.n_edges):
        rows = dm.u_dofs(ied)
        if rows is None:
            continue
        p, q = mesh.edges[ied]
        u[rows] = [un[2 * p], un[2 * p + 1], un[2 * q], un[2 * q + 1]]
    ref = -contact_mass(mesh, dm) @ (G @ un)
    return np.linalg.norm(C.T @ u - ref) / np.linalg.norm(ref)

def count_active(lam, tol=1e-6):
    """
    Nombre de contacts actifs : lambda_i < -tol * max|lambda|.
    Retourne (nombre d'actifs, nombre de points de contact, masque des actifs).
    """
    actifs = lam < -tol * np.abs(lam).max()
    return actifs.sum(), actifs

