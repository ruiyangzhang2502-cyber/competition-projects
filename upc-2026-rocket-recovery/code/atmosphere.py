"""U.S. Standard Atmosphere 1976 (0-86 km) with a flagged isothermal extension.

All inputs/outputs are SI unless a function name says otherwise.
The layer constants below are the standard USSA-1976 values and are checked
against the official table by validate_ussa.py. The extension above 86 km is
NOT the full 1976 upper atmosphere: it is an isothermal approximation used
only for sensitivity runs that leave the validated range, and must not be
presented as an official atmospheric value.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

# --- USSA-1976 defining constants -------------------------------------------
G0 = 9.80665  # m/s^2, standard gravity
R_STAR = 8.31432  # J mol^-1 K^-1, USSA-1976 gas constant
M_AIR = 0.0289644  # kg/mol
R_SPECIFIC = R_STAR / M_AIR  # J kg^-1 K^-1
GAMMA_AIR = 1.4
R0 = 6_356_766.0  # m, effective Earth radius used by USSA-1976
Z_MAX_VALID = 84_852.0  # m, geopotential altitude (86 km geometric approx.)

# Geopotential base heights [m], base temperatures [K], lapse rates [K/m],
# base pressures [Pa].  These are the USSA-1976 layer definitions.
_H_B = np.array(
    [0.0, 11_000.0, 20_000.0, 32_000.0, 47_000.0, 51_000.0, 71_000.0, 84_852.0]
)
_T_B = np.array(
    [288.15, 216.65, 216.65, 228.65, 270.65, 270.65, 214.65, 186.946]
)
_L_B = np.array(
    [-6.5e-3, 0.0, 1.0e-3, 2.8e-3, 0.0, -2.8e-3, -2.0e-3]
)  # K/m, one fewer than layers
_P_B = np.array(
    [101_325.0, 22_632.06, 5_474.889, 868.0187, 110.9063, 66.93887, 3.956420, 0.3734]
)


def geometric_to_geopotential(z_m: float | np.ndarray) -> float | np.ndarray:
    """Convert geometric altitude above mean sea level to geopotential altitude."""
    z = np.asarray(z_m, dtype=float)
    H = R0 * z / (R0 + z)
    return float(H) if H.ndim == 0 else H


def geopotential_to_geometric(H_m: float | np.ndarray) -> float | np.ndarray:
    """Inverse of geometric_to_geopotential."""
    H = np.asarray(H_m, dtype=float)
    z = R0 * H / (R0 - H)
    return float(z) if z.ndim == 0 else z


@dataclass(frozen=True)
class AtmosState:
    z_m: float
    T_K: float
    p_Pa: float
    rho_kg_m3: float
    a_m_s: float
    above_validation_range: bool


def ussa1976(z_m: float | np.ndarray) -> dict[str, np.ndarray | bool]:
    """Return T, p, rho, sound speed at geometric altitude z.

    Valid for 0 <= H <= 84.852 km geopotential (about 86 km geometric).
    Above that, an isothermal extension anchored at 84.852 km is returned and
    `above_validation_range` is True. Below sea level, the first layer is held.
    """
    z = np.asarray(z_m, dtype=float)
    if np.any(~np.isfinite(z)):
        raise ValueError("altitude must be finite")
    H = geometric_to_geopotential(z)
    H_valid = np.clip(H, 0.0, Z_MAX_VALID)
    above = bool(np.any(H > Z_MAX_VALID))
    below = bool(np.any(H < 0.0))

    idx = np.zeros_like(H_valid, dtype=int)
    for j in range(len(_H_B) - 1):
        idx = np.where(H_valid >= _H_B[j], j, idx)
    # At the top boundary, hold the last valid layer (index 6) instead of
    # selecting the nonexistent layer 7.
    idx = np.minimum(idx, len(_L_B) - 1)
    Hb = _H_B[idx]
    Tb = _T_B[idx]
    Lb = _L_B[idx]
    pb = _P_B[idx]
    T = Tb + Lb * (H_valid - Hb)

    with np.errstate(divide="ignore", invalid="ignore"):
        p_grad = pb * np.power(T / Tb, -G0 * M_AIR / (R_STAR * Lb))
        p_iso = pb * np.exp(-G0 * M_AIR * (H_valid - Hb) / (R_STAR * Tb))
    p = np.where(np.abs(Lb) > 0.0, p_grad, p_iso)

    rho = p * M_AIR / (R_STAR * T)
    a = np.sqrt(GAMMA_AIR * R_SPECIFIC * T)

    # Flagged extension above the validated atmosphere. T fixed at 186.946 K;
    # scale height R*T/(g0*M) ~ 5.47 km. Not for final quantitative claims.
    if above:
        H_ext = np.maximum(H, Z_MAX_VALID)
        T_ext = 186.946
        p_s = 0.3734
        H_scale = R_STAR * T_ext / (G0 * M_AIR)
        p_ext = p_s * np.exp(-(H_ext - Z_MAX_VALID) / H_scale)
        T = np.where(H > Z_MAX_VALID, T_ext, T)
        p = np.where(H > Z_MAX_VALID, p_ext, p)
        rho = p * M_AIR / (R_STAR * T)
        a = np.sqrt(GAMMA_AIR * R_SPECIFIC * T)

    if below:
        # Hold the 0 km state for negative geometric altitudes (not physical
        # for this problem, but keeps integration robust if a solver undershoots).
        T = np.where(H < 0.0, _T_B[0], T)
        p = np.where(H < 0.0, _P_B[0], p)
        rho = p * M_AIR / (R_STAR * T)
        a = np.sqrt(GAMMA_AIR * R_SPECIFIC * T)

    out = {"T_K": T, "p_Pa": p, "rho_kg_m3": rho, "a_m_s": a,
           "above_validation_range": above}
    if z.ndim == 0:
        return {k: (float(v) if k != "above_validation_range" else v)
                for k, v in out.items()}
    return out


def state(z_m: float) -> AtmosState:
    """Scalar convenience wrapper returning an AtmosState."""
    if np.ndim(z_m) != 0:
        raise TypeError("state() expects a scalar; use ussa1976() for arrays")
    d = ussa1976(float(z_m))
    return AtmosState(float(z_m), d["T_K"], d["p_Pa"], d["rho_kg_m3"],
                      d["a_m_s"], bool(d["above_validation_range"]))
