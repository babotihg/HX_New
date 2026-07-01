
import numpy as np


def networkf(
    network:  np.ndarray,
    loops:    np.ndarray,
    G:        np.ndarray,
    A_net:    np.ndarray,
    K:        np.ndarray,
    S:        np.ndarray,
    tol:      float = 1e-6,
    max_iter: int   = 100,
) -> np.ndarray:

    no_branches = network.shape[0]
    no_nodes    = int(np.max(network[network > 0]))  # max 1-based real node
    no_loop_rows = loops.shape[0]                    # = no_loops + 1

    # ------------------------------------------------------------------ #
    # Coefficient matrix cF – junction rows are constant                  #
    # ------------------------------------------------------------------ #
    cF = np.zeros((no_branches, no_branches))
    for i in range(1, no_nodes + 1):
        in_  = np.where(network[:, 1] == i)[0]
        out_ = np.where(network[:, 0] == i)[0]
        cF[i - 1, in_]  =  A_net[in_]
        cF[i - 1, out_] = -A_net[out_]

    # ------------------------------------------------------------------ #
    # Jacobian J – same shape as cF; junction rows are also constant      #
    # ------------------------------------------------------------------ #
    G = G.copy()
    G[np.abs(G) <= 1e-10] = 0.0

    J = np.zeros((no_branches, no_branches))
    J[:no_nodes, :] = cF[:no_nodes, :]

    # ------------------------------------------------------------------ #
    # Newton-Raphson iterations                                            #
    # ------------------------------------------------------------------ #
    for _ in range(max_iter):
        # Loop equation rows (all except the constraint row)
        for i in range(no_loop_rows - 1):
            lr = loops[i, :]
            cF[no_nodes + i, :] = lr * K * np.abs(G)
            J [no_nodes + i, :] = lr * 2.0 * K * G

        # Fixed-inlet-flow constraint (last row)
        fixed = np.zeros(no_branches)
        fixed[0]   = -1.0
        cF[-1, :] = fixed
        J [-1, :] = fixed

        F  = cF @ G + S

        try:
            dG = np.linalg.solve(J, -F)
        except np.linalg.LinAlgError:
            dG = np.linalg.lstsq(J, -F, rcond=None)[0]

        G = G + dG

        if np.max(np.abs(F)) < tol:
            break

    return G
