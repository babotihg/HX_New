from collections import deque
import numpy as np


def find_loops(network: np.ndarray) -> np.ndarray:

    no_branches = network.shape[0]
    max_real    = int(np.max(network[network > 0]))
    OUTLET      = max_real + 1          # map -1 sentinel → positive index

    def nidx(n: int) -> int:
        return n if n >= 0 else OUTLET

    num_nodes = OUTLET + 1              # indices 0 … max_real … OUTLET

    # ------------------------------------------------------------------ #
    # Build undirected adjacency list                                      #
    # adj[u] = [(v, branch_idx, is_forward)]                              #
    # ------------------------------------------------------------------ #
    adj: list[list[tuple[int, int, bool]]] = [[] for _ in range(num_nodes)]
    for b in range(no_branches):
        u = nidx(int(network[b, 0]))
        v = nidx(int(network[b, 1]))
        adj[u].append((v, b, True))
        adj[v].append((u, b, False))

    # ------------------------------------------------------------------ #
    # BFS spanning tree starting from inlet node 0                         #
    # ------------------------------------------------------------------ #
    visited       = [False] * num_nodes
    parent_node   = [-1]    * num_nodes
    parent_branch = [-1]    * num_nodes
    parent_fwd    = [True]  * num_nodes

    visited[0]  = True
    tree_set:     set[int] = set()
    non_tree:     list[tuple[int, bool, int, int]] = []
    non_tree_set: set[int] = set()

    queue = deque([0])
    while queue:
        u = queue.popleft()
        for v, b, fwd in adj[u]:
            if not visited[v]:
                visited[v]       = True
                parent_node[v]   = u
                parent_branch[v] = b
                parent_fwd[v]    = fwd
                tree_set.add(b)
                queue.append(v)
            elif b not in tree_set and b not in non_tree_set:
                non_tree_set.add(b)
                non_tree.append((b, fwd, u, v))

    # ------------------------------------------------------------------ #
    # Reconstruct path from root (node 0) to any node via parent pointers #
    # ------------------------------------------------------------------ #
    def path_to_root(node: int) -> list[tuple[int, bool]]:
        path: list[tuple[int, bool]] = []
        cur = node
        while parent_branch[cur] != -1:
            path.append((parent_branch[cur], parent_fwd[cur]))
            cur = parent_node[cur]
        return list(reversed(path))

    # ------------------------------------------------------------------ #
    # Build loop incidence matrix                                          #
    # ------------------------------------------------------------------ #
    no_loops = len(non_tree)
    loops    = np.zeros((no_loops + 1, no_branches), dtype=float)

    for row, (b_idx, b_fwd, u, v) in enumerate(non_tree):
        pu = path_to_root(u)
        pv = path_to_root(v)

        # Lowest common ancestor: length of shared prefix
        lcp = 0
        for (a, _), (c, _) in zip(pu, pv):
            if a == c:
                lcp += 1
            else:
                break

        # Path root→LCA→u  (forward)
        for br, dr in pu[lcp:]:
            loops[row, br] += 1.0 if dr else -1.0

        # Non-tree branch u→v
        loops[row, b_idx] += 1.0 if b_fwd else -1.0

        # Path root→LCA→v  traversed in reverse
        for br, dr in reversed(pv[lcp:]):
            loops[row, br] -= 1.0 if dr else -1.0

    # Last row: fixed-mass-flow-rate constraint (set by networkf)
    loops[-1, 0]  = 1.0
    loops[-1, -1] = 1.0

    return loops
