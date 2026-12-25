## S'il y avait de traction, je fait juste

def traction(tag, x, n):
    if tag == 3:                       # ton bord de Neumann
        return np.array([0.0, -1.0])
    return np.zeros(2)


B, F, c = build_equilibrium(mesh, dm, u_D=u_D, traction=traction)


## SOCP : too slow
def solve_socp(S, B, C, F, c, d_h, mu, tol=1e-9, verbose=False):
    """
    Variables x = (z, lambda, t), S = L L^T (Cholesky bloc par bloc) :

        min  t - mu c^T z - d_h^T lambda
        s.c. B z + C lambda = F
             lambda <= 0
             ||(t - 1, sqrt2 L^T z)|| <= t + 1     (<=> 1/2 z^T S z <= t)

    Retourne z, lam, U, statut.
    """
    nz = S.shape[0]
    nl = C.shape[1]
    nca = B.shape[0]

    # L^T bloc par bloc (blocs 7 x 7 sur la diagonale de S)
    blocks = []
    for k in range(0, nz, 7):
        Sk = S[k:k + 7, k:k + 7].toarray()
        blocks.append(la.cholesky(Sk))          # triangulaire sup = L^T
    LT = sp.block_diag(blocks)

    cost = np.concatenate([-mu * c, -d_h, [1.0]])
    A = sp.hstack([B, C, sp.csr_matrix((nca, 1))])

    # cône linéaire : lambda <= 0
    G_lin  = sp.hstack([sp.csr_matrix((nl, nz)), sp.eye(nl),
                       sp.csr_matrix((nl, 1))])
    # cône du second ordre : h - G x = (t + 1, t - 1, sqrt2 L^T z)
    e_t = sp.hstack([sp.csr_matrix((1, nz + nl)), sp.csr_matrix([[-1.0]])])
    G_soc = sp.vstack([e_t, e_t,
                       sp.hstack([-np.sqrt(2.0) * LT,
                                  sp.csr_matrix((nz, nl + 1))])])
    G = sp.vstack([G_lin, G_soc])
    h = np.concatenate([np.zeros(nl), [1.0, -1.0], np.zeros(nz)])
    dims = {"l": nl, "q": [nz + 2], "s": []}

    solvers.options["show_progress"] = verbose
    solvers.options["abstol"] = tol
    solvers.options["reltol"] = tol
    solvers.options["feastol"] = tol
    sol = solvers.conelp(matrix(cost), to_cvx(G), matrix(h), dims,
                         to_cvx(A), matrix(F))

    x = np.array(sol["x"]).ravel()
    z = x[:nz]
    lam = x[nz:nz + nl]
    U = -np.array(sol["y"]).ravel()
    return z, lam, U, sol["status"]
