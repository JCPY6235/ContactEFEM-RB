"""
Contact de deux demi-disques par éléments finis d'équilibre (super-éléments).

    bord 2 (haut du disque supérieur) : u = mu * (0, -1)
    bord 6 (bas du disque inférieur)  : u = 0
    bords 1 / 4                       : contact (haut / bas)

"""

import sys
import numpy as np

from modules2D import (load_mesh, subdivide, compliance, assemble_S, DofMap,
                       build_equilibrium, contact_operator, build_initial_gap,
                       contact_mass, contact_cone, check_contact_operator,
                       solve_qp, solve_socp, complementary_energy, check_kkt,
                       N_P, traction_operator, write_msh)
from modules2D.shapes import SEG_T, SEG_W

E = 21.5
NU = 0.29
DIRICHLET_TAGS = {2, 6}
CONTACT_TAGS = (1, 4)          # (bord haut, bord bas)
#mu_values = [0.2, 0.25, 0.3, 0.35]

def u_D(tag, x):
    """Déplacement imposé (multiplié par mu dans l'énergie)."""
    if tag == 2:
        return np.array([0.0, -1.0])
    return np.zeros(2)

def SimulContact(muvalues):
    # un seul mu ou une liste de mu : on se ramène toujours à un tableau
    muvalues = np.atleast_1d(muvalues)

    # maillage et numérotation
    mesh, owner = subdivide(load_mesh("PreprocessingData"))
    #mesh.n_elements
    write_msh(mesh, "PreprocessingData/Supermesh.msh")
        
    dm = DofMap(mesh, DIRICHLET_TAGS, CONTACT_TAGS)
    dm.print_summary()
    
    # opérateurs
    S = assemble_S(mesh, compliance(E, NU))
    B, F, c = build_equilibrium(mesh, dm, u_D=u_D)
    C = contact_operator(mesh, dm)
    d_h = build_initial_gap(mesh, dm)
    Mc = contact_mass(mesh, dm)

    # contrôles avant résolution
    #BC = np.hstack([B.toarray(), C.toarray()])
    #print("\n[1] rang [B C] =", np.linalg.matrix_rank(BC), "/", B.shape[0])
    
    # résolution QP
    for mu in muvalues:
        print("\n[3] mu =", mu)
        z, lam, U, status = solve_qp(S, B, C, F, c, d_h, mu)
        Pi = complementary_energy(S, c, d_h, mu, z, lam)
        print("    QP   :", status, " Pi^c = %.10e" % Pi)
        # Froces nodales de contact
        forces = -Mc @ lam
        np.save("Results/StressFields/Stress_mu%.2f.npy" % mu, z)
        np.save("Results/ForPressures/forces_mu%.2f.npy" % mu, forces)
        np.save("Results/ForPressures/lambda_mu%.2f.npy" % mu, lam)

        """
        # conditions d'optimalité (QP)
        res, g = check_kkt(S, B, C, F, c, d_h, mu, z, lam, U)
        print("[4] KKT (QP)")
        for key in res:
            print("    %-15s %.2e" % (key, res[key]))
        """
        # valeurs aux noeuds de contact
        print("\n     x        d        lambda    forces       g_h")
        x = mesh.nodes[dm.up_nodes, 0]
        d = mesh.nodes[dm.up_nodes, 1] - mesh.nodes[dm.low_nodes, 1]
        for i in np.argsort(x):
            print("  %+.3f   %.4f   %+.4e  %+.4e  %+.3e" % (x[i], d[i], lam[i], forces[i], g[i]))

    
if __name__ == "__main__":
    # python Run_contact_EFEM.py 0.2 0.3 0.4  -> list valeurs de mu entrées en ligne de commande
    # python Run_contact_EFEM.py              -> mu_values du code
    if len(sys.argv) > 1:
        mus = []
        for a in sys.argv[1:]:
            mus.append(float(a))
        SimulContact(mus)
    else:
        SimulContact(mu_values)
