import math
from dataclasses import dataclass, field


@dataclass
class HeaderGeometry:
    inlet_Dh:  float = 0.057   # Inlet  header hydraulic diameter [m]
    outlet_Dh: float = 0.057   # Outlet header hydraulic diameter [m]
    header_Dh: float = 0.057     # Distribution header hydraulic diameter [m]


@dataclass
class TubeGeometry:
    length:     float = 18          # Tube length [m]
    pitch:      float = 0.3         # Tube pitch (centre-to-centre) [m]
    depth:      float = 0.3         # Tube depth (flow direction) [m]
    thickness:  float = 0.0019         # Tube wall thickness [m]
    roughness:  float = 2.0e-6         # Internal wall roughness [m]
    n_ports:    int   = 1             # Number of parallel ports per tube
    port_Dh:    float = 0.01        # Port hydraulic diameter [m]
    port_perim: float = 0.0314   # Port wetted perimeter [m]

    @property
    def port_area(self) -> float:
        return math.pi * self.port_Dh ** 2 / 4.0

    @property
    def tube_area_net(self) -> float:
        return self.port_area * self.n_ports


@dataclass
class HXGeometry:

    n_rows:        int            = 3
    n_tubes:       int            = 30
    manifold_type: str            = "Z"
    header:        HeaderGeometry = field(default_factory=HeaderGeometry)
    tube:          TubeGeometry   = field(default_factory=TubeGeometry)

    @property
    def imax(self) -> int:
        return self.n_rows

    @property
    def jmax(self) -> int:
        return self.n_tubes

    @property
    def Srow(self) -> int:
        return self.n_rows + 2

    def summary(self) -> str:
        mtype_desc = ("Z-type  (입출구 반대쪽 / opposite ends)"
                      if self.manifold_type.upper() == "Z"
                      else "U-type  (입출구 같은쪽 / same end)")
        lines = [
            "─── Cooling system Geometry ───────────────────────────",
            f"  매니폴드 타입  Manifold type : {mtype_desc}",
            f"  Tube rows  (imax)          : {self.n_rows}",
            f"  Tube columns (jmax)        : {self.n_tubes}",
            f"  Tube length                : {self.tube.length*1e3:.1f} mm",
            f"  Tube pitch                 : {self.tube.pitch*1e3:.2f} mm",
            f"  Ports per tube             : {self.tube.n_ports}",
            f"  Port diameter              : {self.tube.port_Dh*1e3:.3f} mm",
            f"  Inlet header Dh            : {self.header.inlet_Dh*1e3:.3f} mm",
            f"  Outlet header Dh           : {self.header.outlet_Dh*1e3:.3f} mm",
            "────────────────────────────────────────────────────────",
        ]
        return "\n".join(lines)


def ask_geometry() -> HXGeometry:
    # ── Step 1: Manifold type ──────────────────────────────────────────
    print("\n" + "═" * 56)
    print("  매니폴드 타입 선택  (Select manifold type)")
    print("═" * 56)
    print("  1. Z-type  –  입출구 반대쪽  (inlet and outlet on opposite ends)")
    print("  2. U-type  –  입출구 같은쪽  (inlet and outlet on the same end)")
    print("─" * 56)
    while True:
        try:
            mtype_choice = int(input("  선택 (Enter 1 or 2) [1]: ").strip() or "1")
            if mtype_choice in (1, 2):
                break
        except ValueError:
            pass
        print("  1 또는 2를 입력하세요. (Please enter 1 or 2.)")
    manifold_type = "Z" if mtype_choice == 1 else "U"

    # ── Step 2: Tube geometry ──────────────────────────────────────────
    default = HXGeometry(manifold_type=manifold_type)
    print("\n" + default.summary())
    ans = input("  기본 형상을 사용하시겠습니까? (Use default geometry?) [Y/n]: ").strip().lower()
    if ans in ("n", "no"):
        try:
            n_rows  = int(input(f"  n_rows  (imax) [{default.n_rows}]: ").strip() or default.n_rows)
            n_tubes = int(input(f"  n_tubes (jmax) [{default.n_tubes}]: ").strip() or default.n_tubes)
            return HXGeometry(n_rows=n_rows, n_tubes=n_tubes, manifold_type=manifold_type)
        except ValueError:
            print("  입력 오류 – 기본값 사용. (Invalid input – using defaults.)")
    return default
