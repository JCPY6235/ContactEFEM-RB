"""
Élément fini d'équilibre pour le contact unilatéral sans frottement (2D).

    min  1/2 z^T S z - mu c^T z - d_h^T lambda
    s.c. B z + C lambda = F,   lambda <= 0
"""

from .mesh import Mesh, read_table, load_mesh, write_msh
from .superelement import subdivide
from .shapes import N_P, N_u, traction_operator, NDOF_P, NDOF_U
from .material import compliance
from .element import block_S, assemble_S, stress_at
from .dofs import DofMap, contact_nodes, INTERNE, NEUMANN, DIRICHLET, CONTACT
from .constraints import (edge_block, build_equilibrium, contact_operator,
                          build_initial_gap, contact_mass, contact_cone,
                          check_contact_operator)
from .SolversEFEM import solve_qp, solve_socp, complementary_energy, check_kkt
