"""
Numérotation : sigma (7 ddl par triangle), u (4 ddl par arête hors
Dirichlet, rangés par noeud [u_x(p), u_y(p), u_x(q), u_y(q)]), lambda (1 ddl
par paire de noeuds de contact).
"""

import numpy as np

from .shapes import NDOF_P, NDOF_U

INTERNE = 0
NEUMANN = 1
DIRICHLET = 2
CONTACT = 3


class DofMap:
    """
    Paramètres
    ----------
    mesh           : maillage subdivisé
    dirichlet_tags : étiquettes des bords à déplacement imposé: {2, 6}
    contact_tags   : (étiquette du bord haut, étiquette du bord bas):(1, 4)
    """

    def __init__(self, mesh, dirichlet_tags, contact_tags):
        self.n_elements = mesh.n_elements
        self.nz = NDOF_P * mesh.n_elements

        # type de chaque arête
        self.kind = np.zeros(mesh.n_edges, dtype=int)
        for ied in range(mesh.n_edges):
            tag = mesh.edge_tag[ied]
            if mesh.edge_elements[ied, 1] >= 0:
                self.kind[ied] = INTERNE
            elif tag in dirichlet_tags:
                self.kind[ied] = DIRICHLET
            elif tag in contact_tags:
                self.kind[ied] = CONTACT
            else:
                self.kind[ied] = NEUMANN

        # premier ddl u de chaque arête, -1 pour une arête de Dirichlet
        self.u_offset = -np.ones(mesh.n_edges, dtype=int)
        self.nca = 0
        for ied in range(mesh.n_edges):
            if self.kind[ied] != DIRICHLET:
                self.u_offset[ied] = self.nca
                self.nca += NDOF_U

        # paires de noeuds de contact
        self.tag_up, self.tag_low = contact_tags
        self.up_nodes, self.low_nodes = contact_nodes(mesh, self.tag_up, self.tag_low)
        self.nc = len(self.up_nodes)

    def sigma_dofs(self, iel):
        """Les 7 ddl de sigma du triangle iel."""
        return np.arange(NDOF_P * iel, NDOF_P * iel + NDOF_P)

    def u_dofs(self, ied):
        """Les 4 ddl u de l'arête ied (None pour une arête de Dirichlet)."""
        if self.u_offset[ied] < 0:
            return None
        return np.arange(self.u_offset[ied], self.u_offset[ied] + NDOF_U)

    def print_summary(self):
        print("  ddl sigma        nz  =", self.nz)
        print("  ddl u            nca =", self.nca)
        print("  ddl lambda       nc  =", self.nc)
        print("  triangles        nel =", self.n_elements)
        print("  aretes : internes", np.sum(self.kind == INTERNE),
              "| Neumann", np.sum(self.kind == NEUMANN),
              "| Dirichlet", np.sum(self.kind == DIRICHLET),
              "| contact", np.sum(self.kind == CONTACT))


def contact_nodes(mesh, tag_up, tag_low, tol=1e-8):
    """
    Paires (noeud haut, noeud bas) de la zone de contact.

    On prend les sommets des arêtes d'étiquette tag_up (resp. tag_low), on
    les trie par abscisse, et on vérifie que les deux listes ont les mêmes
    abscisses : la paire i est (up[i], low[i]).
    """
    up = []
    low = []
    for ied in range(mesh.n_edges):
        for v in mesh.edges[ied]:
            if mesh.edge_tag[ied] == tag_up and v not in up:
                up.append(v)
            if mesh.edge_tag[ied] == tag_low and v not in low:
                low.append(v)

    up = np.array(up, dtype=int)
    low = np.array(low, dtype=int)
    if len(up) != len(low):
        raise ValueError("pas le même nombre de noeuds de contact en haut et en bas")

    up = up[np.argsort(mesh.nodes[up, 0])]
    low = low[np.argsort(mesh.nodes[low, 0])]
    if np.max(np.abs(mesh.nodes[up, 0] - mesh.nodes[low, 0])) > tol:
        raise ValueError("les noeuds de contact haut et bas n'ont pas les mêmes abscisses")
    return up, low
