import numpy as np


def create_net(Srow: int, jmax: int, manifold_type: str = "Z") -> np.ndarray:

    net: list[list[int]] = []

    # ── Branch 0: virtual inlet (0) → first real node (1) ─────────────────
    net.append([0, 1])

    # ── Inlet header: column entry-nodes, always left → right ─────────────
    for j in range(1, jmax):                          # j = 1 … jmax-1
        net.append([(j - 1) * Srow + 1, j * Srow + 1])

    # ── Tube + junction branches within every column ───────────────────────
    for j in range(1, jmax + 1):                      # j = 1 … jmax
        for i in range(2 + Srow * (j - 1), Srow * j + 1):
            net.append([i - 1, i])

    # ── Outlet header + final outlet branch ───────────────────────────────
    if manifold_type.upper() == "U":
        # U-type: outlet header runs right → left
        #   branch j=0 : [jmax*Srow, (jmax-1)*Srow]   ← first to collect
        #   branch j=1 : [(jmax-1)*Srow, (jmax-2)*Srow]
        #   …
        #   branch j=jmax-2 : [2*Srow, Srow]
        #   branch j=jmax-1 : [Srow, -1]               ← exit same side as inlet
        for j in range(jmax, 1, -1):                  # j = jmax, jmax-1, … 2
            net.append([j * Srow, (j - 1) * Srow])
        net.append([Srow, -1])
    else:
        # Z-type: outlet header runs left → right (default)
        #   branch j=0 : [Srow, 2*Srow]
        #   …
        #   branch j=jmax-2 : [(jmax-1)*Srow, jmax*Srow]
        #   branch j=jmax-1 : [jmax*Srow, -1]          ← exit opposite side
        for j in range(1, jmax):                      # j = 1 … jmax-1
            net.append([j * Srow, (j + 1) * Srow])
        net.append([Srow * jmax, -1])

    return np.array(net, dtype=int)
