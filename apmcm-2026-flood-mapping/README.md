# Flood Mapping and Emergency Response Optimization from Satellite Imagery

APMCM 2026, Problem A.

## Problem

Estimate newly inundated areas from SAR and pre-disaster optical imagery, assess exposure, and optimise emergency-depot siting for a flood event in Hengzhou City.

## Approach

- leakage-controlled benchmark protocol: spatial-block split (608 / 165 / 143 tiles), paired bootstrap intervals;
- baseline ladder from SAR thresholding to a 13-feature random forest and a compact U-Net ensemble;
- five-channel fusion network (pre/post-disaster optical + SAR) with threshold sweep and seed ensembling;
- four-level inundation-intensity grading and threshold-perturbation propagation analysis;
- exposure scoring and capacity-constrained depot-siting optimisation.

## Key results

- U-Net ensemble on the sealed validation protocol: IoU 0.7593, F1 0.8632, WAPE 0.1346;
- fused five-channel model: OOF IoU 0.7614, F1 0.8645, WAPE 0.1538 at threshold 0.31;
- grading stable within 7.5% of affected units under a +/-0.04 threshold perturbation.

## Reproduce

```bash
pip install -r requirements.txt
python code/download_q3_data.py   # fetch the public remote-sensing inputs
python code/q3_inundation.py
python code/q4_exposure_score.py
python code/q5_optimize.py
```

Raw rasters (about 900 MB) are not included; download scripts are provided.

## AI assistance

See `docs/ai-usage-disclosure.md`.

## License

Code: MIT. Paper and figures: CC BY-NC-ND 4.0.
