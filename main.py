import math
import time
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")          # 화면 없이 파일로 저장 / change to 'TkAgg' for GUI
import matplotlib.pyplot as plt

from geometry      import HXGeometry, ask_geometry
from fluid         import FluidProperties, ask_fluid
from create_net    import create_net
from find_loops    import find_loops
from networkf      import networkf
from pressure_drop import compute_all_dp


# =========================================================================== #
# Boundary condition class
# =========================================================================== #

class BoundaryConditions:
    def __init__(self, m_in: float, P_in: float):
        self.m_in = m_in   # Total mass flow rate [kg/s]
        self.P_in = P_in   # Inlet pressure       [kPa]

    def summary(self) -> str:
        return (
            "─── Boundary Conditions ────────────────────────────────\n"
            f"  총 질량 유량 m_in : {self.m_in*1e3:.2f}  g/s\n"
            f"  입구 압력   P_in  : {self.P_in:.1f}  kPa\n"
            "────────────────────────────────────────────────────────"
        )


def ask_bc() -> BoundaryConditions:
    print("\n─── 경계 조건 입력 (Boundary Conditions) ───────────────")
    while True:
        try:
            m_in = float(input("  총 질량 유량 m_in [kg/s] (예 0.018): ").strip())
            P_in = float(input("  입구 압력   P_in [kPa]  (예 350.0): ").strip())
            return BoundaryConditions(m_in, P_in)
        except ValueError:
            print("  숫자를 입력하세요. (Please enter a number.)")


# =========================================================================== #
# Geometry setup: branch arrays
# =========================================================================== #

def build_branch_arrays(geo: HXGeometry):

    imax = geo.imax
    jmax = geo.jmax
    Srow = geo.Srow
    h    = geo.header
    t    = geo.tube

    network     = create_net(Srow, jmax, geo.manifold_type)
    no_branches = network.shape[0]

    Length = np.zeros(no_branches)
    Dh     = np.zeros(no_branches)
    A      = np.zeros(no_branches)
    A_net  = np.zeros(no_branches)
    btype  = np.zeros(no_branches, dtype=int)

    # ── Inlet header (indices 0 … jmax-1) ────────────────────────────────
    for j in range(jmax):
        Length[j] = t.pitch
        if j == 0:
            btype[j]  = 2
            Dh[j]     = h.inlet_Dh
            A_net[j]  = math.pi * h.inlet_Dh ** 2 / 4.0
        else:
            btype[j]  = 0
            Dh[j]     = h.header_Dh
            A_net[j]  = math.pi * h.header_Dh ** 2 / 4.0
        A[j] = A_net[j]

    # ── Tube + junction branches ──────────────────────────────────────────
    for j in range(jmax):
        for i in range(imax + 1):
            idx        = i + (imax + 1) * j + jmax
            Dh[idx]    = t.port_Dh
            A[idx]     = t.port_area
            A_net[idx] = t.tube_area_net
            if i == 0:
                Length[idx] = h.header_Dh / 2.0
                btype[idx]  = 3
            elif i == imax:
                Length[idx] = h.header_Dh / 2.0
                btype[idx]  = 2
            else:
                Length[idx] = t.length / (imax - 1)
                btype[idx]  = 1

    # ── Outlet header (last jmax branches) ────────────────────────────────
    for j in range(jmax):
        idx         = j + Srow * jmax
        Length[idx] = t.pitch
        if j == jmax - 1:
            btype[idx]  = 3
            Dh[idx]     = h.outlet_Dh
            A_net[idx]  = math.pi * h.outlet_Dh ** 2 / 4.0
        else:
            btype[idx]  = 0
            Dh[idx]     = h.header_Dh
            A_net[idx]  = math.pi * h.header_Dh ** 2 / 4.0
        A[idx] = A_net[idx]

    return network, btype, A, A_net, Length, Dh


# =========================================================================== #
# Initial mass-flux guess
# =========================================================================== #

def initial_G(bc: BoundaryConditions, geo: HXGeometry,
              A: np.ndarray, A_net: np.ndarray,
              no_branches: int) -> np.ndarray:
    jmax = geo.jmax
    n_p  = geo.tube.n_ports

    mass = np.full(no_branches, bc.m_in / jmax / n_p)

    mass[0] = bc.m_in
    for j in range(1, jmax):
        mass[j] = mass[j - 1] - bc.m_in / jmax

    last_out = no_branches - jmax
    mass[last_out] = bc.m_in / jmax
    for j in range(1, jmax):
        mass[last_out + j] = mass[last_out + j - 1] + bc.m_in / jmax

    return mass / A


# =========================================================================== #
# S-vector builder
# =========================================================================== #

def build_S(loops: np.ndarray, dP_grav: np.ndarray,
            G: np.ndarray, no_nodes: int, no_branches: int) -> np.ndarray:
    S = np.zeros(no_branches)
    n_loop_rows = loops.shape[0]
    S[no_nodes : no_nodes + n_loop_rows] = loops @ dP_grav
    S[-1] = G[0]
    return S


# =========================================================================== #
# Post-processing: nodal pressure map
# =========================================================================== #

def compute_node_pressures(
    N1:          np.ndarray,
    N2:          np.ndarray,
    dP:          np.ndarray,
    P_in:        float,
    no_nodes:    int,
    no_branches: int,
) -> tuple[np.ndarray, float]:
    node_P    = np.zeros(no_nodes + 1)
    node_P[1] = P_in - dP[0]

    for i in range(1, no_branches - 1):
        n1, n2 = int(N1[i]), int(N2[i])
        if n2 > 0:
            node_P[n2] = node_P[n1] - dP[i]

    outlet_inlet_node = int(N1[-1])
    P_out = node_P[outlet_inlet_node] - dP[-1]
    return node_P, P_out


# =========================================================================== #
# Main solver
# =========================================================================== #

def solve(geo: HXGeometry, fp: FluidProperties, bc: BoundaryConditions,
          max_iter: int = 200, conv_tol: float = 1e-4) -> dict:
    network, btype, A, A_net, Length, Dh = build_branch_arrays(geo)
    no_branches = network.shape[0]
    no_nodes    = int(np.max(network[network > 0]))
    loops       = find_loops(network)
    no_loops    = loops.shape[0] - 1

    N1 = network[:, 0]
    N2 = network[:, 1]

    mtype = geo.manifold_type.upper()
    print(f"\n  매니폴드 타입 : {mtype}-type")
    print(f"  네트워크     : {no_branches} 브랜치,  {no_nodes} 노드,  {no_loops} 루프")

    G = initial_G(bc, geo, A, A_net, no_branches)

    residual_history: list[float] = []
    t0 = time.time()

    print(f"\n  반복 계산 시작 (max {max_iter} iterations, tol={conv_tol:.0e})")
    print(f"  {'Iter':>5}  {'Residual':>12}  {'Time(s)':>8}")
    print("  " + "─" * 32)

    for iteration in range(1, max_iter + 1):
        iter_t = time.time()

        dP_total, dP_grav, comps = compute_all_dp(
            btype, G, A_net, Length, Dh,
            fp, geo.tube.roughness, geo.header.header_Dh,
        )

        dP_nongrav = dP_total - dP_grav
        G2_safe    = np.where(np.abs(G) > 1e-10, G ** 2, 1.0)
        K          = dP_nongrav / G2_safe

        S     = build_S(loops, dP_grav, G, no_nodes, no_branches)
        G_new = networkf(network, loops, G, A_net, K, S)

        residual = float(np.max(np.abs(G_new - G) / (np.abs(G) + 1e-12)))
        G = G_new
        residual_history.append(residual)

        print(f"  {iteration:>5}  {residual:>12.4e}  {time.time()-iter_t:>8.3f}")

        if residual < conv_tol:
            print(f"\n  ✓ 수렴 완료 (Converged) – {iteration}회 반복")
            break
    else:
        print(f"\n  ⚠ 최대 반복 횟수 도달 (Max iterations reached)")

    elapsed = time.time() - t0

    dP_total, dP_grav, comps = compute_all_dp(
        btype, G, A_net, Length, Dh,
        fp, geo.tube.roughness, geo.header.header_Dh,
    )
    node_P, P_out = compute_node_pressures(
        N1, N2, dP_total, bc.P_in, no_nodes, no_branches,
    )

    return dict(
        G=G, A=A, A_net=A_net,
        network=network, N1=N1, N2=N2,
        btype=btype, Length=Length, Dh=Dh,
        loops=loops, no_nodes=no_nodes, no_branches=no_branches, no_loops=no_loops,
        dP_total=dP_total, dP_grav=dP_grav, comps=comps,
        node_P=node_P, P_out=P_out,
        residual_history=residual_history,
        elapsed=elapsed,
        geo=geo, fp=fp, bc=bc,
    )


# =========================================================================== #
# Results output
# =========================================================================== #

def print_results(res: dict) -> None:
    geo   = res["geo"]
    bc    = res["bc"]
    fp    = res["fp"]
    G     = res["G"]
    A_net = res["A_net"]
    imax  = geo.imax
    jmax  = geo.jmax

    mass_map = np.zeros((imax - 1, jmax))
    for j in range(jmax):
        for i in range(imax - 1):
            idx = (i + 1) + (imax + 1) * j + jmax
            mass_map[i, j] = G[idx] * A_net[idx]

    hdr_in_dP  = sum(res["comps"]["header"][j] for j in range(jmax))
    hdr_out_dP = sum(res["comps"]["header"][j + geo.Srow * jmax]
                     for j in range(jmax))
    fric_dP    = res["comps"]["friction"].sum()
    grav_dP    = res["comps"]["gravity"].sum()

    Re_mean = (G[jmax] * geo.tube.port_Dh
               / fp.mu_l)          # representative tube Re

    print("\n" + "═" * 60)
    print("  계산 결과 (Results)")
    print("═" * 60)
    print(f"  매니폴드 타입              : {geo.manifold_type.upper()}-type")
    print(f"  유체                       : {fp.name}  @  {fp.T_C:+.1f}°C")
    print(f"  계산 시간                  : {res['elapsed']:.2f} s")
    print(f"  대표 Re (튜브 평균)        : {Re_mean:.0f}")
    print("─" * 60)
    print(f"  입구 압력   P_in           : {bc.P_in:.2f}  kPa")
    print(f"  출구 압력   P_out          : {res['P_out']:.2f}  kPa")
    print(f"  총 압력강하 dP_total       : {bc.P_in - res['P_out']:.2f}  kPa")
    print(f"    마찰 dP (튜브)           : {fric_dP:.4f}  kPa")
    print(f"    중력 dP (튜브)           : {grav_dP:.4f}  kPa")
    print(f"    입구 헤더 dP             : {hdr_in_dP:.4f}  kPa")
    print(f"    출구 헤더 dP             : {hdr_out_dP:.4f}  kPa")
    print("─" * 60)
    print(f"  튜브 유량 범위             : "
          f"{mass_map.min()*1e3:.3f} – {mass_map.max()*1e3:.3f}  g/s")
    print(f"  튜브 평균 유량             : {mass_map.mean()*1e3:.3f}  g/s")
    print(f"  유량 분포 불균일도         : "
          f"{(mass_map.max()-mass_map.min())/mass_map.mean()*100:.1f} %")
    print("═" * 60)


def save_plots(res: dict, prefix: str = "result") -> None:
    geo    = res["geo"]
    fp     = res["fp"]
    G      = res["G"]
    A_net  = res["A_net"]
    imax   = geo.imax
    jmax   = geo.jmax
    mtype  = geo.manifold_type.upper()

    mass_map = np.zeros((imax - 1, jmax))
    for j in range(jmax):
        for i in range(imax - 1):
            idx = (i + 1) + (imax + 1) * j + jmax
            mass_map[i, j] = G[idx] * A_net[idx] * 1e3   # g/s

    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    fig.suptitle(
        f"Network Flow  –  {mtype}-type  |  {fp.name} @ {fp.T_C:+.0f}C",
        fontsize=13,
    )

    ax = axes[0]
    ax.semilogy(range(1, len(res["residual_history"]) + 1),
                res["residual_history"], "o-", ms=4)
    ax.set_xlabel("Iteration",       fontsize=11)
    ax.set_ylabel("Max relative dG", fontsize=11)
    ax.set_title("Convergence",      fontsize=11)
    ax.grid(True, which="both", ls="--", alpha=0.5)

    ax = axes[1]
    col_mean = mass_map.mean(axis=0)
    ax.bar(range(1, jmax + 1), col_mean, color="steelblue")
    ax.axhline(col_mean.mean(), color="red", ls="--", label="Mean")
    ax.set_xlabel("Tube column index", fontsize=11)
    ax.set_ylabel("Mass flow [g/s]",   fontsize=11)
    ax.set_title("Column mean flow",   fontsize=11)
    ax.legend()
    ax.grid(True, axis="y", ls="--", alpha=0.5)

    ax   = axes[2]
    x_ax = np.linspace(0, geo.tube.length * 1e3, imax - 1)
    y_ax = np.arange(1, jmax + 1)
    X, Y = np.meshgrid(y_ax, x_ax)
    cf   = ax.contourf(X, Y, mass_map, levels=20, cmap="plasma")
    fig.colorbar(cf, ax=ax, label="Mass flow [g/s]")
    ax.set_xlabel("Tube column",              fontsize=11)
    ax.set_ylabel("Position along tube [mm]", fontsize=11)
    ax.set_title("Flow distribution map",     fontsize=11)

    fig.tight_layout()
    fname = f"{prefix}_{mtype}_flow_result.png"
    fig.savefig(fname, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"\n  Plot saved: {fname}")


# =========================================================================== #
# Entry point
# =========================================================================== #

def main() -> None:
    print("\n" + "╔" + "═" * 56 + "╗")
    print("║" + "  Network Flow Solver  –  Liquid Phase Only".center(56) + "║")
    print("║" + "  냉각시스템 네트워크 유동 해석 (액체 전용)".center(56) + "║")
    print("╚" + "═" * 56 + "╝")

    geo = ask_geometry()
    fp  = ask_fluid()
    bc  = ask_bc()
    print("\n" + bc.summary())

    print("\n  위 조건으로 계산을 시작합니다. (Starting simulation…)")
    res = solve(geo, fp, bc)

    print_results(res)
    save_plots(res)


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\n  계산이 중단되었습니다. (Interrupted by user.)")
        sys.exit(0)
