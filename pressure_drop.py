
import math
import numpy as np
from fluid import FluidProperties


# =========================================================================== #
# Individual component functions
# =========================================================================== #

def _dp_header(G: float, fp: FluidProperties, L: float, Dh: float) -> float:
    return (0.01 * L / Dh * 2.0 + 0.7) * 16.0 * G ** 2 / (2.0 * fp.rho_l) / 1000.0


def _dp_gravity(fp: FluidProperties, L: float) -> float:
    return L * 9.81 * fp.rho_l / 1000.0


def _dp_friction(G: float, fp: FluidProperties, L: float, Dh: float,
                 roughness: float) -> float:

    if abs(G) < 1e-10:
        return 0.0

    Re  = G * Dh / fp.mu_l
    eps = roughness / Dh
    A_c = (2.457 * math.log(1.0 / ((7.0 / Re) ** 0.9 + 0.27 * eps))) ** 16
    B_c = (37530.0 / Re) ** 16
    f   = 2.0 * ((8.0 / Re) ** 12 + 1.0 / (A_c + B_c) ** 1.5) ** (1.0 / 12.0)
    return 2.0 * f * G ** 2 * L / (fp.rho_l * Dh) / 1000.0


def _dp_expansion(G: float, fp: FluidProperties, A_net: float,
                  Dh_header: float) -> float:
    r  = A_net / (math.pi * Dh_header ** 2 / 4.0)
    xi = (1.0 - r) ** 2
    return (xi + r ** 2 - 1.0) * G ** 2 / (2.0 * fp.rho_l) / 1000.0


def _dp_contraction(G: float, fp: FluidProperties, A_net: float,
                    Dh_header: float) -> float:
    r  = A_net / (math.pi * Dh_header ** 2 / 4.0)
    xi = 0.5 * (1.0 - r) ** 0.75
    return (xi + 1.0 - r ** 2) * G ** 2 / (2.0 * fp.rho_l) / 1000.0


# =========================================================================== #
# Vectorised function called by main.py
# =========================================================================== #

def compute_all_dp(
    btype:     np.ndarray,
    G:         np.ndarray,
    A_net:     np.ndarray,
    Length:    np.ndarray,
    Dh:        np.ndarray,
    fp:        FluidProperties,
    roughness: float,
    Dh_header: float,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:

    nb     = len(G)
    dp_hdr = np.zeros(nb)
    dp_grv = np.zeros(nb)
    dp_frc = np.zeros(nb)
    dp_exp = np.zeros(nb)
    dp_con = np.zeros(nb)

    for i in range(nb):
        bt = btype[i]
        g  = float(G[i])

        if bt == 0:
            dp_hdr[i] = _dp_header(g, fp, Length[i], Dh[i])
        elif bt == 1:
            dp_grv[i] = _dp_gravity(fp, Length[i])
            dp_frc[i] = _dp_friction(g, fp, Length[i], Dh[i], roughness)
        elif bt == 2:
            dp_exp[i] = _dp_expansion(g, fp, A_net[i], Dh_header)
        elif bt == 3:
            dp_con[i] = _dp_contraction(g, fp, A_net[i], Dh_header)

    comps = dict(header=dp_hdr, gravity=dp_grv, friction=dp_frc,
                 expansion=dp_exp, contraction=dp_con)
    return dp_hdr + dp_grv + dp_frc + dp_exp + dp_con, dp_grv, comps
