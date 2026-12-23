"""
Souplesse C^-1 en notation de Voigt : eps_v = C^-1 sig_v,
avec sig_v = [s11, s22, s12] et eps_v = [e11, e22, 2 e12].
"""

import numpy as np


def compliance(E, nu, plane_strain=True):
    """Matrice de souplesse C^-1 (3, 3)."""
    if plane_strain:
        return (1.0 + nu) / E * np.array([[1.0 - nu, -nu, 0.0],
                                          [-nu, 1.0 - nu, 0.0],
                                          [0.0, 0.0, 2.0]])
    return 1.0 / E * np.array([[1.0, -nu, 0.0],
                               [-nu, 1.0, 0.0],
                               [0.0, 0.0, 2.0 * (1.0 + nu)]])
