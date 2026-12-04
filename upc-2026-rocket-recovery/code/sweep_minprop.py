"""Minimum-propellant feasibility scan (read-only w.r.t. unified_70_0, dt=0.05).

For each propellant loading m_prop, scan a (tau_ig, dt_burn) grid and report the
feasible combinations and the most robust one (largest reserve margin).
"""
import copy
import unified_70_0 as u

LOCK = u.build_lock()
DT = 0.05
TAU_GRID = (10, 15, 20)
DT_GRID = (26, 28, 30, 32)

def scan_mprop(mprop_t):
    lk = copy.deepcopy(LOCK)
    lk["m_prop_kg"] = mprop_t * 1000.0
    lk["m0_kg"] = 130000.0 + mprop_t * 1000.0
    feas = []
    for tau in TAU_GRID:
        for dtb in DT_GRID:
            res = u.simulate(lk, tau_ig_s=tau, dt_burn_s=dtb, dt=DT)
            c = res["criteria"]
            ok = (c["q_pass"] and c["n_pass"] and c["reserve_pass"]
                  and c["td_v_pass"] and c["td_h_pass"])
            if ok:
                feas.append((c["reserve_check_kg"], tau, dtb,
                             c["q_max_Pa"] / 1e3, c["n_max_g0"],
                             res["stations"]["11km"]["V_m_s"]))
    return feas

if __name__ == "__main__":
    print("m_prop/t | n_feasible | best: margin_t, tau, dtb, q_kPa, n_g0, V11", flush=True)
    for mp in (112, 116, 120, 124, 128):
        feas = scan_mprop(mp)
        if feas:
            best = max(feas, key=lambda x: x[0])
            print("%7.0f | %10d | +%.2f t, tau=%.0f, dtb=%.0f, q=%.1f kPa, n=%.3f, V11=%.0f"
                  % (mp, len(feas), best[0] / 1e3, best[1], best[2], best[3], best[4], best[5]),
                  flush=True)
        else:
            print("%7.0f | %10d | (none feasible)" % (mp, len(feas)), flush=True)
