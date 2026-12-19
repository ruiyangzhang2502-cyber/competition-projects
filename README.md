# Mathematical modeling and physics competitions

Three team projects from 2026 explore how to map a flood, design a drying schedule and simulate a reusable rocket landing. Each case includes the submitted paper, implementation and figures.

[Flood mapping](apmcm-2026-flood-mapping/) · [Herb drying](cumcm-2026-herb-drying/) · [Rocket recovery](upc-2026-rocket-recovery/) · [Run locally](#run-locally)

## Key results

| Competition | Question | Reported result |
| --- | --- | --- |
| [APMCM · Problem A](apmcm-2026-flood-mapping/paper/main.pdf) | How much land in Hengzhou was newly flooded? | The satellite analysis estimated **12.05 km²** of new inundation. |
| [CUMCM · Problem A](cumcm-2026-herb-drying/paper/paper.pdf) | When does the entire herb reach the target moisture level? | The baseline schedule took **about 57 hours** to reach 0.15 kg/kg throughout the cylinder. |
| [UPC · Problem A](upc-2026-rocket-recovery/paper/main.pdf) | How much propellant remains after a simulated landing? | The paper's nominal trajectory left **19.6 t** above a 10 t reserve. |

## Approach

### Flood mapping and emergency response

The team combined radar and optical imagery to separate new inundation from existing water. Spatially separated tiles helped test how well the model generalized. The resulting maps informed exposure scores and emergency depot locations.

[Methods](apmcm-2026-flood-mapping/README.md) · [Area estimates](apmcm-2026-flood-mapping/results/q3_area_stats.csv) · [Flood map](apmcm-2026-flood-mapping/figures/q3_overview.pdf) · [Depot locations](apmcm-2026-flood-mapping/figures/q5_depot_siting.pdf)

### Heat and moisture transport in herb drying

A radial diffusion model tracks temperature and moisture from the surface to the core. The team calibrated the model against drying curves, compared staged schedules and explored a physics-informed neural network for variable diffusivity.

[Methods](cumcm-2026-herb-drying/README.md) · [Problem statement](cumcm-2026-herb-drying/problem.pdf) · [Schedule comparison](cumcm-2026-herb-drying/figures/fig6_schedules.png)

### Reusable rocket recovery

The simulation follows a first stage from separation to touchdown. The study compares the propellant budget with the loads experienced during descent and examines how uncertainty affects the landing.

[Methods](upc-2026-rocket-recovery/README.md) · [Trajectory](upc-2026-rocket-recovery/figures/fig_trajectory.pdf) · [Mass profile](upc-2026-rocket-recovery/figures/fig_mass_profile.pdf)

## Run locally

Choose one project and open its folder before installing dependencies. Each project has its own requirements. The following commands run the baseline drying model from the repository root.

```bash
cd cumcm-2026-herb-drying
python -m pip install -r requirements.txt
python code/run_all.py
```

- **Flood mapping** · The [download script](apmcm-2026-flood-mapping/code/download_q3_data.py) retrieves satellite inputs. The [inference script](apmcm-2026-flood-mapping/code/q3_inundation.py) also expects trained checkpoints in `models/q2_a3/`. Those files are absent from the public repository. The [saved results](apmcm-2026-flood-mapping/results/) are available for inspection.
- **Herb drying** · The [baseline driver](cumcm-2026-herb-drying/code/run_all.py) writes tables to `results/` and diagnostic plots to `reports/figs/` inside the project.
- **Rocket recovery** · See the [project guide](upc-2026-rocket-recovery/README.md#reproduce) for the separate simulation, parameter sweep and figure commands.

## AI assistance

Read the individual disclosures for [flood mapping](apmcm-2026-flood-mapping/docs/ai-usage-disclosure.md), [herb drying](cumcm-2026-herb-drying/docs/ai-usage-disclosure.md) and [rocket recovery](upc-2026-rocket-recovery/docs/ai-usage-disclosure.md).

## License

[MIT](LICENSE) covers the code. The papers and figures use CC BY-NC-ND 4.0.

[Ruiyang Zhang](https://github.com/ruiyangzhang2502-cyber) · [Water quality forecasting](https://github.com/ruiyangzhang2502-cyber/water-quality-forecasting)
