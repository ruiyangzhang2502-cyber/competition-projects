"""Compute Sutton-Graves stagnation heat flux along the unified trajectory
and a normal-load estimate at the 6-DOF peak angle of attack.

Inputs are read from existing verified results only (unified_run.json station
density/speed); this script derives heat flux via the standard Sutton-Graves
correlation qdot = k * sqrt(rho/Rn) * V^3 with the locked constants
k_ref = 1.7415e-4, Rn = 3.5 m. It does NOT re-run the trajectory.
"""
import math

K_REF = 1.7415e-4   # NASA TFAWS / Sutton-Graves Earth constant
RN = 3.5            # equivalent stagnation radius (m)

# (station, rho kg/m3, V m/s) from unified_run.json G1 densities + station speeds
pts = [
    ("70 km", 8.282861e-5, 1666.6667),
    ("50 km", 0.001026878, 1775.4249),
    ("16 km", 0.166470847, 900.8496),
    ("11 km", 0.364801564, 800.9539),
    ("5 km",  0.736428421, 564.3236),
]

print("Sutton-Graves stagnation convective heat flux")
print("qdot = %.4e * sqrt(rho/%.1f) * V^3" % (K_REF, RN))
print()
for name, rho, V in pts:
    qdot = K_REF * math.sqrt(rho / RN) * V ** 3
    print("  %-6s rho=%10.4e  V=%9.1f  qdot=%9.1f W/m2 = %6.2f kW/m2"
          % (name, rho, V, qdot, qdot / 1e3))

# normal-load estimate at the 6-DOF peak alpha (9 deg)
q = 130200.0
S = 38.4845
CNa = 1.55          # normal-force slope near M ~ 1.5-2 (from cn_alpha_mach table)
alpha = math.radians(9.0)
m = 160000.0
g0 = 9.80665
N = q * S * CNa * alpha
n_normal = N / (m * g0)
print()
print("Normal-load estimate at 6-DOF peak alpha = 9 deg")
print("  q = %.0f Pa, S = %.4f m2, CNa = %.2f, m = %.0f kg" % (q, S, CNa, m))
print("  N = q*S*CNa*alpha = %.4e N" % N)
print("  n_normal = %.3f g0" % n_normal)
print("  combined |n| = sqrt(4.46^2 + %.3f^2) = %.3f g0"
      % (n_normal, math.hypot(4.46, n_normal)))
