# Powered-Descent Recovery of a Reusable Rocket First Stage

University Physics Competition 2026, Problem A.

## Problem

Given the separation state at 70 km and 6,000 km/h (dry mass 130 t, LOX/CH4 stage 7 m x 65 m), compute the minimum remaining propellant needed for a controlled return and vertical landing on a sea platform, together with the trajectory, safety envelope, control margins, and uncertainties.

## Approach

- unified 3-DOF point-mass trajectory from separation to touchdown (no piecewise handoff inconsistency);
- U.S. Standard Atmosphere 1976 with Mach-dependent drag;
- entry burn and throttled landing burn, propellant ledger with reserve margin;
- joint optimisation of initial flight-path angle and entry-burn ignition timing, plus sweeps over dynamic-pressure limits;
- Monte Carlo analysis of execution and environment dispersions.

## Key results

Nominal design (`m0 = 258 t`, `T_max = 6.9 MN`, `Isp = 300 s`, 15 s ignition delay, 30 s burn):

- peak dynamic pressure 126.9 kPa (limit 150 kPa);
- peak load factor 4.46 g (limit 5 g);
- 11 km handoff at 801 m/s with 187.6 t mass; touchdown at 3.05 m/s vertical and 0.31 m/s horizontal;
- 19.6 t of propellant margin above the 10 t reserve.

These are the paper's nominal numbers; the repository code reproduces the trajectory and the sweeps.

## Repository layout

```
code/       atmosphere, unified trajectory, burn sweeps, thermal and figure scripts
paper/      LaTeX source and compiled paper (23 pages)
figures/    result figures
results/    run summaries (JSON, tables)
docs/       AI-assistance disclosure
```

## Reproduce

```bash
pip install -r requirements.txt
python code/unified_full.py     # unified trajectory + tables
python code/sweep_minprop.py    # minimum-propellant sweep
python code/make_figures.py     # regenerate figures
```

Compile the paper with `pdflatex` (run twice for references).

## AI assistance

See `docs/ai-usage-disclosure.md`.

## License

Code: MIT. Paper and figures: CC BY-NC-ND 4.0.
