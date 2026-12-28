# Expected results (paper numbers)

VoD val, four seeds (0–3), mean ± std. Checkpoints are evaluated every epoch from 51 to 80; **best** is by entire-area R11 mAP.

| Model | R11 mAP (best epoch) | R40 mAP (best epoch) | Corridor mAP (R11) |
|---|---|---|---|
| Radar M3-Net (repro.) | 54.65 ± 0.88 | 52.35 ± 0.55 | 70.65 ± 0.50 |
| 4D-MambaNet w/o RCS input | 54.59 ± 0.84 | 52.29 ± 0.49 | 71.18 ± 0.17 |
| **4D-MambaNet** | **56.08 ± 0.19** | **53.91 ± 0.20** | **72.88 ± 1.20** |

Per seed, 4D-MambaNet R11: 56.226 / 56.156 / 56.154 / 55.797 (seeds 0–3).

Paired two-sided t-test (n = 4), 4D-MambaNet vs. M3-Net repro:

- R11 best: +1.43, p = 0.059
- R40 best: +1.55, p = 0.017

All statistics of the paper: `python tools/analysis/paper_statistics.py`.

## Per-epoch files

| File | Content |
|---|---|
| `per_epoch_vod.csv` | VoD R11 AP, epochs 51-80, every run |
| `per_epoch_vod_r40.csv` | VoD R11 and R40 AP at the best epoch and epochs 76-80. For local attention (`M3-Net_local_attn_3st`), R40 is given at the best epoch of seeds 0-3, which is what the paper uses |
| `per_epoch_tj4d.csv` | TJ4DRadSet AP, epochs 51-80 |
| `per_epoch_vod_extra_runs.csv` | VoD R11 AP of the completed runs that are not used in the tables |
| `per_epoch_tj4d_extra_runs.csv` | TJ4DRadSet AP of the second set of 4D-MambaNet runs and of one run with seed 4 |
| `released_code_check.csv` | Re-evaluation of 60 checkpoints (14 ablation models and the TJ4DRadSet baseline, best epoch of seeds 0-3) with the released code, batch size 8. Models with `random_order_at_inference = yes` contain a random order at inference and may vary |
| `paper_statistics.csv` | output of `tools/analysis/paper_statistics.py --out`: means, standard deviations, differences, 95% CIs and p-values |

| Model name in the files | Experiment |
|---|---|
| `MambaNet-B` | 4D-MambaNet |
| `M3-Net` | Radar M3-Net (repro.) |
| `E2_rcs_only` | second set of baseline runs (extra BEV branch, output not used by the detection heads) |
| `E0_per_frame`, `E1_*`, `E3_attention` | per-frame variant, scan orders, global attention |
| `E4c_no_input_rcs_no_prior` | 4D-MambaNet w/o RCS input |
| `E6_xcout`, `E6_xc4_xcout` | block placement |
| `M3-Net_no_rcs` | Radar M3-Net (repro.) w/o RCS |
| `M3-Net_no_mixer` | Radar M3-Net (repro.), PTv3 stage removed |
| `M3-Net_local_attn_3st` | local PTv3 attention at three stages (seeds 0-9) |
| `BEVprior_mamba`, `BEVprior_mamba_no_rcs`, `BEVprior_m3net` | Table 7 (b), (c), (d) |

| TJ4DRadSet (best epoch) | mAP_3D | mAP_BEV |
|---|---|---|
| Radar M3-Net (repro.) | 33.53 ± 0.41 | 38.87 ± 0.83 |
| **4D-MambaNet** | **34.60 ± 0.57** | **39.63 ± 0.30** |

Runtime (RTX 3090): 4D-MambaNet 11.14 ± 0.26 FPS (network), 10.36 ± 0.44 FPS (end-to-end); 14.73 M parameters built, 10.30 M executed at inference.

**Note:** seed-to-seed variance on VoD is about 0.2–0.9 mAP (R11); always compare means over seeds 0–3.

| Model name in the `_extra_runs` files | Runs |
|---|---|
| `M3-Net_seeds4to9` | Radar M3-Net (repro.), seeds 4-9; continues the sweep of `M3-Net` (seeds 0-3) |
| `M3-Net_second_sweep` | Radar M3-Net (repro.), seeds 0-9, trained with an earlier version of the code base, same model and training settings |
| `M3-Net_no_fixed_seed` | Radar M3-Net (repro.), six runs without a fixed seed; the `seed` column is only a run number |
| `MambaNet-B_repeat` | 4D-MambaNet, seed 0, trained on another GPU |
| `M3-Net_local_attn_3st_repeat` | local PTv3 attention at three stages, repeated run with seed 7 |
| `MambaNet-B_second_set` | 4D-MambaNet on TJ4DRadSet, seeds 0-3, trained on another GPU |
| `MambaNet-B_seed4` | 4D-MambaNet on TJ4DRadSet, seed 4 (no baseline run with this seed) |

Together with the four seeds of the tables, the first three rows are the 26 completed baseline runs of Section 4.3 of the paper: 54.67 +- 0.84 mAP, best run 55.80.
