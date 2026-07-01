from dataclasses import dataclass


# =========================================================================== #
# Data class
# =========================================================================== #

@dataclass
class FluidProperties:

    name:  str    # Fluid name / label
    T_C:   float  # Temperature [°C]
    rho_l: float  # Liquid density          [kg/m³]
    mu_l:  float  # Liquid dynamic viscosity [Pa·s]

    def summary(self) -> str:
        lines = [
            f"─── Fluid : {self.name} ──────────────────────────────────",
            f"  Temperature    T      : {self.T_C:+.1f}  °C",
            f"  Liquid density rho_l  : {self.rho_l:.2f}  kg/m³",
            f"  Liquid viscosity mu_l : {self.mu_l*1e6:.2f}  μPa·s",
            f"  Kinematic visc.  nu   : {self.mu_l/self.rho_l*1e6:.4f}  mm²/s",
            "────────────────────────────────────────────────────────",
        ]
        return "\n".join(lines)


# =========================================================================== #
# Predefined fluid database
#
# Format:  fluid_name → { T_degC → FluidProperties(...) }
#
# Sources: ASHRAE Fundamentals Handbook, NIST WebBook.
#          Approximate values — use CoolProp/REFPROP for precision work.
# =========================================================================== #

FLUID_DB: dict[str, dict[int, FluidProperties]] = {

    "Water": {
          5: FluidProperties("Water",   5, rho_l=999.9, mu_l=1519e-6),
         10: FluidProperties("Water",  10, rho_l=999.7, mu_l=1307e-6),
         20: FluidProperties("Water",  20, rho_l=998.2, mu_l=1002e-6),
         30: FluidProperties("Water",  30, rho_l=995.7, mu_l= 798e-6),
         40: FluidProperties("Water",  40, rho_l=992.2, mu_l= 653e-6),
         50: FluidProperties("Water",  50, rho_l=988.1, mu_l= 547e-6),
         60: FluidProperties("Water",  60, rho_l=983.2, mu_l= 467e-6),
         70: FluidProperties("Water",  70, rho_l=977.8, mu_l= 404e-6),
         80: FluidProperties("Water",  80, rho_l=971.8, mu_l= 355e-6),
         90: FluidProperties("Water",  90, rho_l=965.3, mu_l= 315e-6),
    },

}


# =========================================================================== #
# Interactive input helpers
# =========================================================================== #

def _float_input(prompt: str, default: float) -> float:
    raw = input(f"  {prompt} [{default}]: ").strip()
    return float(raw) if raw else default


def _ask_custom() -> FluidProperties:
    print("\n  ── 사용자 정의 유체 물성 입력 (Custom fluid properties) ──")
    name  = input("  유체 이름 (Fluid name): ").strip() or "Custom"
    T_C   = _float_input("온도 T [°C]", 20.0)
    rho_l = _float_input("액체 밀도  rho_l  [kg/m³]  (예 1000.0)", 1000.0)
    mu_l  = _float_input("액체 점도  mu_l   [Pa·s]   (예 1.0e-3)",  1.0e-3)
    return FluidProperties(name, T_C, rho_l, mu_l)


def ask_fluid() -> FluidProperties:

    fluid_names = list(FLUID_DB.keys())

    print("\n" + "═" * 58)
    print("  유체 선택  (Select fluid)")
    print("═" * 58)
    for idx, name in enumerate(fluid_names, start=1):
        temps = sorted(FLUID_DB[name].keys())
        t_str = ", ".join(f"{t:+d}°C" for t in temps)
        print(f"  {idx}. {name:<22s}  ({t_str})")
    print(f"  {len(fluid_names)+1}. Custom   (직접 입력)")
    print("─" * 58)

    while True:
        try:
            choice = int(input("  선택 (Enter number): ").strip())
            if 1 <= choice <= len(fluid_names):
                break
            if choice == len(fluid_names) + 1:
                fp = _ask_custom()
                print("\n" + fp.summary())
                return fp
        except ValueError:
            pass
        print("  올바른 번호를 입력하세요. (Please enter a valid number.)")

    selected_name = fluid_names[choice - 1]
    temp_options  = sorted(FLUID_DB[selected_name].keys())

    print(f"\n  {selected_name} 온도 선택 (Select temperature):")
    for idx, t in enumerate(temp_options, start=1):
        fp_tmp = FLUID_DB[selected_name][t]
        print(f"    {idx}. {t:+4d}°C"
              f"  rho={fp_tmp.rho_l:.1f} kg/m³"
              f"  mu={fp_tmp.mu_l*1e6:.1f} μPa·s")

    while True:
        try:
            t_choice = int(input("  선택 (Enter number): ").strip())
            if 1 <= t_choice <= len(temp_options):
                break
        except ValueError:
            pass
        print("  올바른 번호를 입력하세요.")

    fp = FLUID_DB[selected_name][temp_options[t_choice - 1]]
    print("\n" + fp.summary())
    return fp
