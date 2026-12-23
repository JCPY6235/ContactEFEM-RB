"""
Contact de deux demi-disques par éléments finis d'équilibre (super-éléments).

    bord 2 (haut du disque supérieur) : u = mu * (0, -1)
    bord 6 (bas du disque inférieur)  : u = 0
    bords 1 / 4                       : contact (haut / bas)

Usage : python run_contact_efem.py [mu]
"""

import sys
import numpy as np

from modules2D import (load_mesh, subdivide, compliance, assemble_S, DofMap,
                       build_equilibrium, contact_operator, build_initial_gap,
                       contact_mass, contact_cone, check_contact_operator,
                       solve_qp, solve_socp, complementary_energy, check_kkt,
                       N_P, traction_operator)
from modules2D.shapes import SEG_T, SEG_W

E = 21.5
NU = 0.29
DIRICHLET_TAGS = {2, 6}
CONTACT_TAGS = (1, 4)          # (bord haut, bord bas)


def u_D(tag, x):
    """Déplacement imposé (multiplié par mu dans l'énergie)."""
    if tag == 2:
        return np.array([0.0, -1.0])
    return np.zeros(2)


def boundary_resultant(mesh, dm, z, tag):
    """Résultante INT sigma_h n ds sur les arêtes du bord tag."""
    R = np.zeros(2)
    for ied in range(mesh.n_edges):
        if mesh.edge_tag[ied] != tag:
            continue
        iel = mesh.edge_elements[ied, 0]
        T = traction_operator(mesh.outward_normal(ied, iel))
        a, b = mesh.nodes[mesh.edges[ied]]
        L = mesh.edge_length(ied)
        x0 = mesh.nodes[mesh.elements[iel][0]]
        for k in range(2):
            x = (1.0 - SEG_T[k]) * a + SEG_T[k] * b
            R += SEG_W[k] * L * (T @ N_P(x - x0) @ z[dm.sigma_dofs(iel)])
    return R


def main(mu=0.2):
    # maillage et numérotation
    mesh, owner = subdivide(load_mesh("PreprocessingData"))
    dm = DofMap(mesh, DIRICHLET_TAGS, CONTACT_TAGS)
    dm.print_summary()

    # opérateurs
    S = assemble_S(mesh, compliance(E, NU, plane_strain=True))
    B, F, c = build_equilibrium(mesh, dm, u_D=u_D)
    C = contact_operator(mesh, dm)
    d_h = build_initial_gap(mesh, dm)
    Mc = contact_mass(mesh, dm)

    # contrôles avant résolution
    BC = np.hstack([B.toarray(), C.toarray()])
    print("\n[1] rang [B C] =", np.linalg.matrix_rank(BC), "/", B.shape[0])
    G, h = contact_cone(mesh, dm.up_nodes, dm.low_nodes)
    print("[2] ||C^T u + M_c G u_n|| rel = %.2e"
          % check_contact_operator(mesh, dm, C, G))

    # résolution QP et SOCP
    print("\n[3] mu =", mu)
    z, lam, U, status = solve_qp(S, B, C, F, c, d_h, mu)
    z2, lam2, U2, status2 = solve_socp(S, B, C, F, c, d_h, mu)
    Pi = complementary_energy(S, c, d_h, mu, z, lam)
    Pi2 = complementary_energy(S, c, d_h, mu, z2, lam2)
    print("    QP   :", status, " Pi^c = %.10e" % Pi)
    print("    SOCP :", status2, " Pi^c = %.10e" % Pi2,
          " ecart lam = %.1e" % (np.linalg.norm(lam - lam2) / np.linalg.norm(lam)))

    # conditions d'optimalité (QP)
    res, g = check_kkt(S, B, C, F, c, d_h, mu, z, lam, U)
    print("\n[4] KKT (QP)")
    for key in res:
        print("    %-15s %.2e" % (key, res[key]))

    # forces : contact et réactions aux bords de Dirichlet
    print("\n[5] force de contact -INT lambda_h = %.6e" % -(Mc @ lam).sum())
    for tag in sorted(DIRICHLET_TAGS):
        R = boundary_resultant(mesh, dm, z, tag)
        print("    bord %d : INT sigma_h n = (%+.6e, %+.6e)" % (tag, R[0], R[1]))

    # valeurs aux noeuds de contact
    print("\n     x        d        lambda        g_h")
    x = mesh.nodes[dm.up_nodes, 0]
    d = mesh.nodes[dm.up_nodes, 1] - mesh.nodes[dm.low_nodes, 1]
    for i in np.argsort(x):
        print("  %+.3f   %.4f   %+.4e   %+.3e" % (x[i], d[i], lam[i], g[i]))


if __name__ == "__main__":
    if len(sys.argv) > 1:
        main(float(sys.argv[1]))
    else:
        main()
