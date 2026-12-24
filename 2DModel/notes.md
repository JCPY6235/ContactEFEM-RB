# Notes

## Lien entre C (EFEM) et G (formulation en déplacement)

Les deux matrices s'appliquent à deux types de déplacement différents :

- **G** (n_λ × 2n_v) agit sur un déplacement nodal continu u_n, celui de la formulation en déplacement. Sa ligne i vaut (G u_n)_i = u_y(bas_i) − u_y(haut_i).
- **Cᵀ** (n_λ × n_U) agit sur les déplacements d'arête u de l'EFEM.

Pour les comparer, on prend un champ nodal continu u_n et on recopie ses valeurs nodales sur chaque arête : u = P u_n. La relation dit alors :

    Cᵀ (P u_n) = −M_c G u_n

Restreint aux déplacements continus, l'opérateur de contact de l'EFEM est donc exactement la contrainte nodale G de la formulation en déplacement, pondérée par la masse M_c et au signe près.


## S'il y avait de traction, je fait juste

def traction(tag, x, n):
    if tag == 3:                       # ton bord de Neumann
        return np.array([0.0, -1.0])
    return np.zeros(2)


B, F, c = build_equilibrium(mesh, dm, u_D=u_D, traction=traction)



