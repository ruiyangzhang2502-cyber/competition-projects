# Herb Drying: Coupled Heat and Moisture Transport in a Cylindrical Medicinal Herb

CUMCM 2026 (China Undergraduate Mathematical Contest in Modeling), Problem A.

## Problem

A cylindrical medicinal herb (radius 2 cm, length 25 cm, initial temperature 28 C, initial moisture 2.55 kg/kg) is dried in a chamber with time-varying conditions. The tasks are: (1) model radial temperature and moisture evolution; (2) extend to multi-stage long-horizon drying; (3) determine when the moisture falls below 0.15 kg/kg everywhere; (4) re-calibrate and re-optimise after a process change.

## Approach

- 1-D radial heat/moisture diffusion with convective boundary conditions, calibrated on the provided temperature/moisture curves;
- staged drying model with continuity between preheat and constant-temperature phases;
- endpoint-constrained schedule search (safety margin on the 0.15 kg/kg threshold);
- a Kirchhoff-transformed PINN surrogate to represent variable diffusivity, used for the innovation and robustness analysis;
- grid/step/conservation checks and sensitivity analysis.

## Key results

- Baseline schedule reaches the 0.15 kg/kg threshold everywhere in roughly 57 h; schedule optimisation and the Kirchhoff-PINN extension reduce the required time (see `paper/paper.pdf` for the full comparisons and sensitivity tables);
- conservation and grid-refinement checks are reported in the paper's validation section.

## Repository layout

```
code/       model, identification, optimisation, PINN surrogate, validation scripts
data/附件/  original contest attachments and result templates
paper/      submitted paper PDF
problem.pdf problem statement
figures/    selected result figures
docs/       AI-assistance disclosure
```

## Reproduce

```bash
pip install -r requirements.txt
python code/run_all.py        # reproduce the main figures/tables (writes to ./results)
```

The scripts were written for the contest environment; paths in the top-level driver assume the
repository root as the working directory. See `code/run_all.py` for the full sequence.

## AI assistance

See `docs/ai-usage-disclosure.md`.

## License

Code: MIT. Paper and figures: CC BY-NC-ND 4.0.
