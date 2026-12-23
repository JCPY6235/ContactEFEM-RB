"""
Lecture du maillage FreeFEM (PreprocessingData) et géométrie.
"""

import os
import numpy as np


def read_table(path, dtype=float):
    """
    Lit un tableau écrit par FreeFEM :
        première ligne   : nrows ncols
        lignes suivantes : les valeurs
    """
    with open(path) as f:
        header = f.readline().split()
        nrows, ncols = int(header[0]), int(header[1])
        values = [float(v) for v in f.read().split()]

    if len(values) != nrows * ncols:
        raise ValueError(path + " : nombre de valeurs différent de l'en-tête")
    return np.array(values).reshape(nrows, ncols).astype(dtype)


class Mesh:
    """
    Maillage triangulaire.

        nodes         (nv, 2)  coordonnées des noeuds
        elements      (ne, 3)  sommets de chaque triangle
        edges         (na, 2)  sommets de chaque arête
        edge_elements (na, 2)  les deux triangles voisins de l'arête,
                               -1 en deuxième position pour une arête de bord
        edge_tag      (na,)    étiquette FreeFEM du bord, 0 si arête interne
    """

    def __init__(self, nodes, elements, edges, edge_elements, edge_tag):
        self.nodes = nodes
        self.elements = elements
        self.edges = edges
        self.edge_elements = edge_elements
        self.edge_tag = edge_tag

        self.n_nodes = nodes.shape[0]
        self.n_elements = elements.shape[0]
        self.n_edges = edges.shape[0]

    def area(self, iel):
        """Aire du triangle iel."""
        x0, x1, x2 = self.nodes[self.elements[iel]]
        v1 = x1 - x0
        v2 = x2 - x0
        return 0.5 * abs(v1[0] * v2[1] - v1[1] * v2[0])

    def edge_length(self, ied):
        """Longueur de l'arête ied."""
        a, b = self.nodes[self.edges[ied]]
        return np.sqrt((b[0] - a[0]) ** 2 + (b[1] - a[1]) ** 2)

    def outward_normal(self, ied, iel):
        """
        Normale unitaire à l'arête ied, sortante du triangle iel.

        On prend la normale (t_y, -t_x) et on la retourne si elle pointe
        vers le sommet de iel opposé à l'arête. Deux triangles voisins
        obtiennent donc des normales opposées.
        """
        a, b = self.nodes[self.edges[ied]]
        t = b - a
        n = np.array([t[1], -t[0]]) / np.sqrt(t[0] ** 2 + t[1] ** 2)

        for v in self.elements[iel]:
            if v not in self.edges[ied]:
                x_opp = self.nodes[v]
        if np.dot(x_opp - a, n) > 0.0:
            n = -n
        return n

    def print_summary(self):
        n_bord = np.sum(self.edge_elements[:, 1] < 0)
        print("  noeuds    :", self.n_nodes)
        print("  triangles :", self.n_elements)
        print("  aretes    :", self.n_edges,
              "(", self.n_edges - n_bord, "internes,", n_bord, "de bord )")


def load_mesh(data_dir):
    """Charge le maillage depuis le dossier PreprocessingData."""
    nodes = read_table(os.path.join(data_dir, "Nodes_tab.txt"), float)
    elements = read_table(os.path.join(data_dir, "Elements_tab.txt"), int)
    edges = read_table(os.path.join(data_dir, "Edges_tab.txt"), int)
    internal = read_table(os.path.join(data_dir, "InternalEdges_tab.txt"), int)
    boundary = read_table(os.path.join(data_dir, "BoundaryEdges_tab.txt"), int)

    n_edges = edges.shape[0]
    edge_elements = -np.ones((n_edges, 2), dtype=int)
    edge_tag = np.zeros(n_edges, dtype=int)

    # arêtes internes : [numéro d'arête, triangle 0, triangle 1]
    for ied, e0, e1 in internal:
        edge_elements[ied, 0] = e0
        edge_elements[ied, 1] = e1

    # arêtes de bord : [étiquette, numéro d'arête, triangle]
    for tag, ied, iel in boundary:
        edge_elements[ied, 0] = iel
        edge_tag[ied] = tag

    return Mesh(nodes, elements, edges, edge_elements, edge_tag)


def write_msh(mesh, path):
    """
    Écrit le maillage au format .msh de FreeFEM (lisible par readmesh) :

        nv nt nbe
        x y étiquette                  (nv lignes)
        i j k région                   (nt lignes, numéros à partir de 1)
        i j étiquette                  (nbe lignes, arêtes de bord)

    Étiquette d'un noeud : la plus grande étiquette des arêtes de bord qui
    le contiennent, 0 pour un noeud intérieur (même règle que FreeFEM).
    Arêtes de bord orientées avec le domaine à gauche. Région 0 partout.
    """
    boundary = []
    for ied in range(mesh.n_edges):
        if mesh.edge_elements[ied, 1] < 0:
            boundary.append(ied)

    labels = np.zeros(mesh.n_nodes, dtype=int)
    for ied in boundary:
        for v in mesh.edges[ied]:
            labels[v] = max(labels[v], mesh.edge_tag[ied])

    with open(path, "w") as f:
        f.write("%d %d %d\n" % (mesh.n_nodes, mesh.n_elements, len(boundary)))

        for v in range(mesh.n_nodes):
            f.write("%.12g %.12g %d\n" % (mesh.nodes[v, 0], mesh.nodes[v, 1], labels[v]))

        for iel in range(mesh.n_elements):
            i, j, k = mesh.elements[iel] + 1
            f.write("%d %d %d 0\n" % (i, j, k))

        for ied in boundary:
            a, b = mesh.edges[ied]
            # sommet du triangle voisin opposé à l'arête
            for v in mesh.elements[mesh.edge_elements[ied, 0]]:
                if v != a and v != b:
                    c = v
            A, B, Cc = mesh.nodes[a], mesh.nodes[b], mesh.nodes[c]
            cross = (B[0] - A[0]) * (Cc[1] - A[1]) - (B[1] - A[1]) * (Cc[0] - A[0])
            if cross < 0.0:            # domaine à droite : on inverse l'arête
                a, b = b, a
            f.write("%d %d %d\n" % (a + 1, b + 1, mesh.edge_tag[ied]))
