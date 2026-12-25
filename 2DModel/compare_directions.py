"""
Comparaison des 4 directions de contact pour mu = 0.2 :
  figure 1 : pression lambda le long du bord de contact
  figure 2 : lambda, g_h et lambda_i g_h,i (complémentarité)
"""
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, ".")
from modules2D import (load_mesh, subdivide, compliance, assemble_S, DofMap,
                       build_equilibrium, contact_operator, contact_trace, 
                       count_active, build_initial_gap, solve_qp, check_kkt)

E = 21.5
NU = 0.29
MU = 0.2
DIRECTIONS = ["vertical", "normale", "maitre", "symetrique"]
COULEURS = ["#257de0", "#f47230", "#00b894", "#f2a600"]
STYLES = ["-", "-", "-", (0, (4, 3))]
LARGEURS = [3.0, 1.8, 1.8, 1.8]      # vertical plus épais : symetrique se superpose
OUT = sys.argv[1] if len(sys.argv) > 1 else "."


def u_D(tag, x):
    if tag == 2:
        return np.array([0.0, -1.0])
    return np.zeros(2)


mesh, owner = subdivide(load_mesh("PreprocessingData"))
dm = DofMap(mesh, {2, 6}, (1, 4))
S = assemble_S(mesh, compliance(E, NU))
B, F, c = build_equilibrium(mesh, dm, u_D=u_D)

x = mesh.nodes[dm.up_nodes, 0]
order = np.argsort(x)
x = x[order]

res = {}
for d in DIRECTIONS:
    C = contact_operator(mesh, dm, direction=d)
    d_h = build_initial_gap(mesh, dm, direction=d)
    z, lam, U, status = solve_qp(S, B, C, F, c, d_h, MU)
    kkt, g = check_kkt(S, B, C, F, c, d_h, MU, z, lam, U)
    tr = contact_trace(mesh, dm, z, direction=d)
    nbr_actifs, actifs = count_active(lam[order])
    res[d] = (lam[order], g[order], tr[order], nbr_actifs, x[actifs])
    print("%-10s %s  min lam = %+.4e  lam^T g_h = %+.2e  max|lam_i g_i| = %.2e"
          % (d, status, lam.min(), lam @ g, np.abs(lam * g).max()))

np.savez(OUT + "/directions_mu%.2f.npz" % MU, x=x,
         **{d + "_lam": res[d][0] for d in DIRECTIONS},
         **{d + "_g": res[d][1] for d in DIRECTIONS},
         **{d + "_trace": res[d][2] for d in DIRECTIONS},
         **{d + "_nbr_actifs": res[d][3] for d in DIRECTIONS},
         **{d + "_Abscisses_actifs": res[d][4] for d in DIRECTIONS}
         )
# figure 1 : pressions
fig, ax = plt.subplots(figsize=(7, 4.2))
for d, col, ls, lw in zip(DIRECTIONS, COULEURS, STYLES, LARGEURS):
    ax.plot(x, res[d][0], linestyle=ls, color=col, lw=lw, label=d)
ax.set_xlabel("x")
ax.set_ylabel(r"$\lambda$")
ax.set_title(r"Pression de contact, $\mu$ = %.2f" % MU)
ax.grid(alpha=0.3)
ax.legend(frameon=False)
fig.tight_layout()
fig.savefig(OUT + "/pressions_mu%.2f.png" % MU, dpi=130)

# figure 2 : lambda, g_h, lambda_i g_h,i
fig, axs = plt.subplots(1, 3, figsize=(14, 4.2))
titres = [r"$\lambda$", r"$g_h = d_h + C^T U$", r"$\lambda_i\, g_{h,i}$"]
for d, col, ls, lw in zip(DIRECTIONS, COULEURS, STYLES, LARGEURS):
    lam, g = res[d]
    for ax, y in zip(axs, [lam, g, lam * g]):
        ax.plot(x, y, linestyle=ls, color=col, lw=lw, label=d)
for ax, t in zip(axs, titres):
    ax.set_title(t)
    ax.set_xlabel("x")
    ax.grid(alpha=0.3)
axs[0].legend(frameon=False)
fig.suptitle(r"Complémentarité, $\mu$ = %.2f" % MU)
fig.tight_layout()
fig.savefig(OUT + "/complementarite_mu%.2f.png" % MU, dpi=130)