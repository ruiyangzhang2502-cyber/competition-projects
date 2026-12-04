"""Q5: Emergency supply depot siting + allocation (capacity-constrained weighted p-median).

Demand units: Q4 units with new inundation >= 0.01 km2.
Demand: d_i = P_i * (1 + beta * R_i) * (0.6 + 0.4 * score_i / 100)   [risk-weighted affected population]
Candidates: units with R_i <= 5% and road_km > 0 (safe & road-accessible).
Model: min sum_i sum_j d_i * dist_ij * x_ij
  s.t. sum_j y_j = K; sum_j x_ij = 1; sum_i d_i x_ij <= C * y_j; x_ij <= y_j
Solved in two stages: greedy weighted p-median (with swap refinement), then capacity-aware assignment.

Outputs:
  docs/A_协作系统/Q5_优化设定.md (generated separately)
  results/A/q5_solution.csv
  results/A/q5_assignment.csv
  results/A/q5_sensitivity.csv
  results/A/q5_manifest.json
"""
from __future__ import annotations

import hashlib
import json
import os
import time
import numpy as np
import pandas as pd

BETA = 1.0
K_MAIN = 5
CAP_FACTOR = 1.2  # capacity = CAP_FACTOR * mean demand per depot
CAND_RATIO_MAX = 0.05
DEMAND_MIN_NEW_KM2 = 0.01


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def greedy_pmedian(dist, demand, weights, K, init=None):
    """Choose K facilities minimizing sum_i d_i * min_j dist_ij (dist: n_dem x n_cand)."""
    n_cand = dist.shape[1]
    best_total = np.inf
    chosen = []
    d = demand * weights
    cur = np.full(dist.shape[0], np.inf)
    for _ in range(K):
        best_j, best_new = -1, np.inf
        for j in range(n_cand):
            if j in chosen:
                continue
            newd = np.minimum(cur, dist[:, j])
            tot = float((d * newd).sum())
            if tot < best_new:
                best_new, best_j = tot, j
        chosen.append(best_j)
        cur = np.minimum(cur, dist[:, best_j])
    return chosen, float((d * cur).sum())


def swap_refine(dist, d, chosen, max_iter=50):
    """1-swap local search."""
    chosen = list(chosen)
    n_cand = dist.shape[1]
    cur = np.min(dist[:, chosen], axis=1)
    total = float((d * cur).sum())
    improved = True
    it = 0
    while improved and it < max_iter:
        improved = False
        it += 1
        for pos in range(len(chosen)):
            others = chosen[:pos] + chosen[pos + 1:]
            base = np.min(dist[:, others], axis=1) if others else np.full(dist.shape[0], np.inf)
            for j in range(n_cand):
                if j in chosen:
                    continue
                newd = np.minimum(base, dist[:, j])
                tot = float((d * newd).sum())
                if tot < total - 1e-9:
                    chosen[pos] = j
                    total = tot
                    cur = newd
                    improved = True
                    break
            if improved:
                break
    return chosen, total


def assign_with_capacity(dist, d, chosen, capacity):
    """Nearest assignment, then greedy re-assignment when capacity exceeded."""
    n_dem = dist.shape[0]
    sub = dist[:, chosen]  # n_dem x K
    order = np.argsort(sub, axis=1)
    assign = order[:, 0].copy()
    served = np.zeros(len(chosen))
    for i in range(n_dem):
        served[assign[i]] += d[i]
    # fix overloads
    for k in range(len(chosen)):
        if served[k] <= capacity:
            continue
        idx = np.where(assign == k)[0]
        idx = idx[np.argsort(-sub[idx, k])]  # farthest first
        for i in idx:
            if served[k] <= capacity:
                break
            for alt in order[i, 1:]:
                if served[alt] + d[i] <= capacity:
                    served[k] -= d[i]
                    served[alt] += d[i]
                    assign[i] = alt
                    break
    return assign, served, sub


def solve(dist, demand, weights, K, capacity):
    chosen, _ = greedy_pmedian(dist, demand, weights, K)
    d = demand * weights
    chosen, obj_siting = swap_refine(dist, d, chosen)
    assign, served, sub = assign_with_capacity(dist, d, chosen, capacity)
    dists = sub[np.arange(len(assign)), assign]
    obj_final = float((d * np.where(np.isfinite(dists), dists, 0.0)).sum())
    return {"chosen": chosen, "objective": obj_final, "objective_siting": obj_siting,
            "assign": assign, "served": served,
            "dist_km": dists, "unserved": int((~np.isfinite(dists)).sum())}


def main():
    os.makedirs("results/A", exist_ok=True)
    df = pd.read_csv("data/processed/A/q4_exposure/q4_exposure.csv")

    # --- demand units ---
    dem_mask = df["new_km2"] >= DEMAND_MIN_NEW_KM2
    dem = df[dem_mask].copy()
    dem["demand"] = dem["pop_2020"] * (1 + BETA * dem["ratio_region"].clip(0, 1)) * (
        0.6 + 0.4 * dem["score"] / 100.0)
    dem = dem[dem["demand"] > 1e-6].reset_index(drop=True)

    # --- candidate depots ---
    cand = df[(df["ratio_region"] <= CAND_RATIO_MAX) & (df["road_km"] > 0)].copy().reset_index(drop=True)
    print(f"demand units: {len(dem)} | total demand: {dem['demand'].sum():.0f} | candidates: {len(cand)}")

    dx = dem["center_x"].values[:, None] - cand["center_x"].values[None, :]
    dy = dem["center_y"].values[:, None] - cand["center_y"].values[None, :]
    dist = np.sqrt(dx * dx + dy * dy) / 1000.0  # km

    d_main = dem["demand"].values
    w_main = np.ones_like(d_main)
    capacity = CAP_FACTOR * d_main.sum() / K_MAIN
    res = solve(dist, d_main, w_main, K_MAIN, capacity)
    print("objective:", round(res["objective"], 1), "| capacity:", round(capacity))

    # --- solution table ---
    sol_rows = []
    for k, j in enumerate(res["chosen"]):
        c = cand.iloc[j]
        sel = res["assign"] == k
        sol_rows.append({
            "depot_id": f"D{k+1}",
            "unit_id": c["unit_id"],
            "x": round(float(c["center_x"]), 1),
            "y": round(float(c["center_y"]), 1),
            "capacity_packs_per_day": round(float(capacity), 1),
            "served_demand": round(float(res["served"][k]), 1),
            "utilization": round(float(res["served"][k] / capacity), 3),
            "n_demand_units": int(sel.sum()),
            "max_dist_km": round(float(res["dist_km"][sel].max()), 2) if sel.any() else 0.0,
            "mean_dist_km": round(float(res["dist_km"][sel].mean()), 2) if sel.any() else 0.0,
            "intensity_class": int(c["intensity_class"]),
            "ratio_region": float(c["ratio_region"]),
        })
    sol = pd.DataFrame(sol_rows)
    sol.to_csv("results/A/q5_solution.csv", index=False, encoding="utf-8")

    assign_rows = []
    for i in range(len(dem)):
        k = res["assign"][i]
        assign_rows.append({
            "demand_unit_id": dem.iloc[i]["unit_id"],
            "depot_id": f"D{k+1}",
            "demand": round(float(dem.iloc[i]["demand"]), 1),
            "pop_2020": float(dem.iloc[i]["pop_2020"]),
            "ratio_region": float(dem.iloc[i]["ratio_region"]),
            "score": float(dem.iloc[i]["score"]),
            "dist_km": round(float(res["dist_km"][i]), 2),
        })
    pd.DataFrame(assign_rows).to_csv("results/A/q5_assignment.csv", index=False, encoding="utf-8")

    # --- sensitivity ---
    sens = []
    def run_case(name, K, capf, beta=BETA, note=""):
        dem2 = df[df["new_km2"] >= DEMAND_MIN_NEW_KM2].copy()
        dem2["demand"] = dem2["pop_2020"] * (1 + beta * dem2["ratio_region"].clip(0, 1)) * (
            0.6 + 0.4 * dem2["score"] / 100.0)
        dem2 = dem2[dem2["demand"] > 1e-6].reset_index(drop=True)
        cap = capf * dem2["demand"].sum() / K
        r = solve(dist, dem2["demand"].values, np.ones(len(dem2)), K, cap)
        sens.append({
            "scheme": name, "K": K, "cap_factor": capf, "beta": beta,
            "objective": round(r["objective"], 1),
            "total_demand": round(float(dem2["demand"].sum()), 1),
            "mean_depot_demand": round(float(r["served"].mean()), 1),
            "max_maxdist_km": round(float(max(
                r["dist_km"][r["assign"] == k].max() if (r["assign"] == k).any() else 0
                for k in range(K))), 2),
            "unserved_units": r["unserved"],
            "note": note,
        })
        return r

    run_case("K3", 3, CAP_FACTOR)
    run_case("K7", 7, CAP_FACTOR)
    run_case("cap1.0", K_MAIN, 1.0)
    run_case("cap1.5", K_MAIN, 1.5)
    run_case("beta0.5", K_MAIN, CAP_FACTOR, beta=0.5)
    pd.DataFrame(sens).to_csv("results/A/q5_sensitivity.csv", index=False, encoding="utf-8")

    # --- checks ---
    assert len(sol) == K_MAIN
    assert res["unserved"] == 0, "all demand units must be served"
    assert (sol["utilization"] <= 1.0 + 1e-6).all(), "capacity must hold"
    assert (cand.iloc[res["chosen"]]["ratio_region"] <= CAND_RATIO_MAX + 1e-9).all()

    manifest = {
        "task": "A-Q5-01/02",
        "metrics_version": "q5_v0.1",
        "split_sha256": "b2177d13c6bd7732515bd3b7fdc6ae26ea8f790aafd6a8f7c9fd58b2b3255122",
        "task_type": "emergency supply depot siting and allocation",
        "decision_time": "2026-07-16 (post-event SAR acquisition) + 24 h",
        "demand_definition": "d_i = P_i*(1+beta*R_i)*(0.6+0.4*score_i/100), demand units new_km2>=0.01 km2",
        "beta": BETA, "K": K_MAIN, "capacity": capacity,
        "candidate_rule": "ratio_region<=5% and road_km>0",
        "distance": "Euclidean between 1 km unit centroids (no routing data; approximation registered)",
        "solver": "greedy weighted p-median + 1-swap refinement + capacity-aware assignment",
        "inputs": {
            "q4_exposure": {"path": "data/processed/A/q4_exposure/q4_exposure.csv",
                            "sha256": sha256_file("data/processed/A/q4_exposure/q4_exposure.csv")},
            "q3_class_map": {"path": "data/processed/A/q3/q3_inundation_map.tif",
                             "sha256": sha256_file("data/processed/A/q3/q3_inundation_map.tif")},
        },
        "results": {
            "objective_weighted_demand_distance": round(res["objective"], 1),
            "total_demand": round(float(d_main.sum()), 1),
            "n_demand_units": int(len(dem)),
            "n_candidates": int(len(cand)),
            "mean_served_dist_km": round(float(res["dist_km"].mean()), 2),
            "max_served_dist_km": round(float(res["dist_km"].max()), 2),
        },
        "sensitivity": sens,
        "contains_test": False,
        "notes": [
            "OSM hospital/shelter layers are nearly empty in the study area; demand relies on population, flood ratio, Q4 score.",
            "Euclidean distance approximates road travel; no network routing data available.",
            "kappa = 1 standard relief pack per person per day (assumption).",
        ],
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    json.dump(manifest, open("results/A/q5_manifest.json", "w", encoding="utf-8"), indent=2, ensure_ascii=False)

    print("\nsolution:\n", sol.to_string(index=False))
    print("\nsensitivity:\n", pd.DataFrame(sens).to_string(index=False))


if __name__ == "__main__":
    main()
