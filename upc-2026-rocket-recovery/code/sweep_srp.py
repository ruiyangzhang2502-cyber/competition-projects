"""SRP effective-thrust correction sweep (independent, read-only w.r.t. unified_70_0).

Models supersonic retropropulsion thrust loss as an effective-thrust factor k:
    effective thrust = k * T_max   (deceleration reduced)
    mass flow rate unchanged        (fuel still burned at nominal rate)
This is implemented WITHOUT editing unified_70_0.py by passing a lock in which
both T_max_N and Isp_s are multiplied by k, so that inside the integrator
    T = u * (k*T_max),   mdot = -u*(k*T_max)/(k*Isp*g0) = -u*T_max/(Isp*g0).
"""
import sys
import copy
import unified_70_0 as u

LOCK = u.build_lock()

def run(k):
    lk = copy.deepcopy(LOCK)
    lk["T_max_N"] = LOCK["T_max_N"] * k
    lk["Isp_s"] = LOCK["Isp_s"] * k
    res = u.simulate(lk, dt=0.01)
    c = res["criteria"]
    st11 = res["stations"]["11km"]
    return dict(
        k=k,
        q_max_kPa=round(c["q_max_Pa"] / 1e3, 2),
        q_max_h_km=c["q_max_h_km"],
        n_max_g0=c["n_max_g0"],
        V11_m_s=round(st11["V_m_s"], 1),
        prop11_t=round(c["prop11_kg"] / 1e3, 2),
        land_fuel_t=round(c["land_fuel_kg"] / 1e3, 2),
        prop_td_t=round(c["prop_td_kg"] / 1e3, 2),
        margin_t=round(c["reserve_check_kg"] / 1e3, 2),
        td_vr=round(c["td_vr_m_s"], 2),
        q_pass=c["q_pass"],
        n_pass=c["n_pass"],
        reserve_pass=c["reserve_pass"],
    )

if __name__ == "__main__":
    print("k_thr | q_max/kPa | q_h/km | n_max/g0 | V11/m/s | prop11/t | land_fuel/t | margin/t | td_vr | pass")
    for k in (1.0, 0.9, 0.8):
        r = run(k)
        ok = "PASS" if (r["q_pass"] and r["n_pass"] and r["reserve_pass"]) else "FAIL"
        print("%5.2f | %8.2f | %6.2f | %7.3f | %7.1f | %7.2f | %9.2f | %8.2f | %5.2f | %s"
              % (r["k"], r["q_max_kPa"], r["q_max_h_km"], r["n_max_g0"], r["V11_m_s"],
                 r["prop11_t"], r["land_fuel_t"], r["margin_t"], r["td_vr"], ok))
