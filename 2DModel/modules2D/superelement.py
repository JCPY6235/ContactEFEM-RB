"""
Super-éléments : chaque triangle est découpé en 3 autour de son centre de
gravité.

Un triangle à contraintes affines a 12 - 7 - 3 = 2 modes cinématiques
parasites (u non rigide avec B^T u = 0). Le super-élément en a
24 - 21 - 3 = 0 (Fraeijs de Veubeke ; Kempeneers, thèse 2005, §4.4-4.5).
"""

import numpy as np

from .mesh import Mesh


def subdivide(mesh):
    """
    Découpe chaque triangle (a, b, c) en 3 sous-triangles autour de son
    centre de gravité g :

           T0 = (a, b, g)   <- arête (a,b)
           T1 = (b, c, g)   <- arête (b,c)
           T2 = (c, a, g)   <- arête (c,a)

           
    Retour
    ------
    sub   : le maillage subdivisé
    owner : (3*ne,) triangle d'origine de chaque sous-triangle
    """
    nv0 = mesh.n_nodes
    ne0 = mesh.n_elements

    # 1. Noeuds : les centres de gravité sont ajoutés à la suite
    #    (numéros nv0, nv0+1, ...). Les noeuds d'origine gardent leur numéro,
    #    donc les noeuds de contact aussi.
    centres = np.zeros((ne0, 2))
    for iel in range(ne0):
        centres[iel] = np.mean(mesh.nodes[mesh.elements[iel]], axis=0)
    nodes = np.vstack([mesh.nodes, centres])

    # 2. Sous-triangles : 3 par triangle d'origine
    elements = np.zeros((3 * ne0, 3), dtype=int)
    owner = np.zeros(3 * ne0, dtype=int)
    for iel in range(ne0):
        a, b, c = mesh.elements[iel]
        g = nv0 + iel
        elements[3 * iel + 0] = [a, b, g]
        elements[3 * iel + 1] = [b, c, g]
        elements[3 * iel + 2] = [c, a, g]
        owner[3 * iel: 3 * iel + 3] = iel

    # 3. Arêtes : d'abord celles d'origine, dans le même ordre (leurs numéros
    #    et leurs étiquettes restent valables), puis les nouvelles.
    #    Le dictionnaire donne le numéro d'une arête à partir de ses deux
    #    sommets rangés dans l'ordre croissant.
    edge_number = {}
    edge_list = []
    for p, q in mesh.edges:
        key = (min(p, q), max(p, q))
        edge_number[key] = len(edge_list)
        edge_list.append([key[0], key[1]])

    for iel in range(3 * ne0):
        u, v, w = elements[iel]
        for p, q in [(u, v), (v, w), (w, u)]:
            key = (min(p, q), max(p, q))
            if key not in edge_number:
                edge_number[key] = len(edge_list)
                edge_list.append([key[0], key[1]])

    edges = np.array(edge_list, dtype=int)
    n_edges = edges.shape[0]

    # 4. Triangles voisins de chaque arête
    edge_elements = -np.ones((n_edges, 2), dtype=int)
    for iel in range(3 * ne0):
        u, v, w = elements[iel]
        for p, q in [(u, v), (v, w), (w, u)]:
            ied = edge_number[(min(p, q), max(p, q))]
            if edge_elements[ied, 0] < 0:
                edge_elements[ied, 0] = iel
            else:
                edge_elements[ied, 1] = iel

    # 5. Étiquettes : celles d'origine, 0 pour les arêtes créées (internes)
    edge_tag = np.zeros(n_edges, dtype=int)
    edge_tag[:mesh.n_edges] = mesh.edge_tag

    sub = Mesh(nodes, elements, edges, edge_elements, edge_tag)
    return sub, owner
