# Experimental Results — 6G-WIDS

All results below were produced by running `python -m detection.ml_detector` and `python -m evaluation.benchmark` on the repository code.

## 1. Held-Out Training Split (80/20 Stratified, `seed=42`)
- Dataset: `1500` frames (`1200` train / `300` test), `7` features
- Held-out accuracy: `89.00%`
- Metadata file: `models/random_forest_model/rf_wids_meta.json`

### Feature Importance (Model Reliance, Not Causation)
| Feature | Gini Importance | Permutation Importance (Mean +/- Std) |
|---|---:|---:|
| `pilot_data_ratio` | 0.320 | 0.293 +/- 0.016 |
| `median_sc_power` | 0.145 | 0.091 +/- 0.011 |
| `max_to_median_ratio` | 0.145 | 0.068 +/- 0.011 |
| `global_mean_power` | 0.115 | 0.030 +/- 0.010 |
| `flagged_sc_ratio` | 0.101 | 0.037 +/- 0.011 |
| `global_std_power` | 0.088 | 0.028 +/- 0.010 |
| `sc_power_variance` | 0.086 | 0.031 +/- 0.011 |

## 2. Channel Comparison (`seed=123`, `SNR=10 dB`, `JSR=-5..15 dB`, 200 frames/channel)
| Channel | Detector | Binary Acc | Binary F1 | FPR | Multiclass Acc | Latency (ms) |
|---|---|---:|---:|---:|---:|---:|
| AWGN | RULE_BASED | 75.0% | 80.0% | 0.0% | 75.0% | 0.0003 |
| AWGN | RANDOM_FOREST | 96.0% | 97.3% | 0.0% | 95.5% | 44.4240 |
| RAYLEIGH | RULE_BASED | 75.0% | 80.0% | 0.0% | 75.0% | 0.0004 |
| RAYLEIGH | RANDOM_FOREST | 92.0% | 94.6% | 14.0% | 91.0% | 42.1698 |
| RICIAN | RULE_BASED | 75.0% | 80.0% | 0.0% | 75.0% | 0.0003 |
| RICIAN | RANDOM_FOREST | 89.0% | 92.5% | 16.0% | 89.0% | 43.1409 |

## 3. Unseen-SNR Generalisation (Rayleigh, outside `0..20 dB` training range)
| SNR (dB) | Rule-Based MultiAcc (FPR) | Random Forest MultiAcc (FPR) |
|---:|---|---|
| -5 dB | 45.0% (100.0% FPR) | 55.0% (100.0% FPR) |
| +25 dB | 75.6% (0.0% FPR) | 84.4% (2.5% FPR) |

## 4. JSR Sweep with FPR (Rayleigh, `SNR=10 dB`, 20 clean frames)
| JSR (dB) | Rule TPR (FPR) | RF TPR (FPR) | RF Per-Attack TPR `[B / P / N]` |
|---:|---|---|---|
| -5 dB | 0.0% (0.0%) | 85.0% (30.0%) | `[100% / 100% / 55%]` |
| 0 dB | 33.3% (0.0%) | 86.7% (30.0%) | `[70% / 100% / 90%]` |
| +5 dB | 100.0% (0.0%) | 100.0% (30.0%) | `[100% / 100% / 100%]` |
| +10 dB | 100.0% (0.0%) | 100.0% (30.0%) | `[100% / 100% / 100%]` |
| +15 dB | 100.0% (0.0%) | 100.0% (30.0%) | `[100% / 100% / 100%]` |

Note: With only 20 clean frames in the JSR sweep, each false positive changes FPR by 5%.

## 5. Phase 1 — Baseline vs. Independent-Channel Comparison (`RAYLEIGH`, `SNR=10 dB`, `seed=123`)
| Eval Mode | Detector | Bin Acc | Precision | Recall | Macro F1 | FPR | Multi Acc |
|---|---|---:|---:|---:|---:|---:|---:|
| `baseline` | `RULE_BASED` | 75.5% | 100.0% | 67.3% | 76.9% | 0.0% | 75.5% |
| `baseline` | `RF_BASELINE` | 93.5% | 97.2% | 94.0% | 92.6% | 8.0% | 92.5% |
| `baseline` | `RF_INDEP` | 90.0% | 93.9% | 92.7% | 88.2% | 18.0% | 88.0% |
| `independent_channel` | `RULE_BASED` | 75.0% | 100.0% | 66.7% | 76.4% | 0.0% | 75.0% |
| `independent_channel` | `RF_BASELINE` | 93.0% | 97.2% | 93.3% | 83.6% | 8.0% | 83.0% |
| `independent_channel` | `RF_INDEP` | 92.0% | 94.1% | 95.3% | 92.0% | 18.0% | 92.0% |

Training on `baseline` frames drops multiclass accuracy from `92.5%` to `83.0%` under `independent_channel` fading (`PILOT` recall falls from `98.0%` to `72.0%`). Training directly on `independent_channel` (`rf_wids_independent.joblib`) recovers `92.0%` Macro F1 at the cost of a higher FPR (`18.0%`).

## 6. Phase 2 — Low-SNR False Positives (`RAYLEIGH`, `baseline`, `seed=999`)
- Root cause: At `-5 dB` SNR, noise power (~3.16x signal) lifts `CLEAN` `global_mean_power` to `4.18` (vs. `4.26` for `BARRAGE` at `+10 dB`). Scale-invariant `pilot_data_ratio` remains stable at `~1.00`.
- Training-data diversity test (`RF_WIDE`, `-5..20 dB`, held-out `82.50%`) vs. `RF_BASE` (`0..20 dB`, held-out `89.00%`):

| SNR (dB) | Model | Bin Acc | FPR | Macro F1 | Multi Acc |
|---:|---|---:|---:|---:|---:|
| -5 dB | `RF_BASE` | 75.0% | 100.0% | 46.1% | 50.6% |
| -5 dB | `RF_WIDE` | 80.0% | 30.0% | 77.0% | 76.9% |
| +10 dB | `RF_BASE` | 93.1% | 7.5% | 89.4% | 89.4% |
| +10 dB | `RF_WIDE` | 91.2% | 2.5% | 87.4% | 87.5% |
| +25 dB | `RF_BASE` | 88.1% | 0.0% | 87.7% | 87.5% |
| +25 dB | `RF_WIDE` | 86.9% | 0.0% | 82.5% | 83.1% |

## 7. Phase 3 — Multi-Seed Validation (`mode=baseline`, 5 seeds: `[7, 21, 42, 99, 123]`)
| Metric | Mean +/- Std |
|---|---:|
| Accuracy | 88.67% +/- 1.61% |
| Precision | 96.80% +/- 1.15% |
| Recall | 90.00% +/- 2.48% |
| Macro F1 | 88.82% +/- 1.55% |
| FPR | 9.00% +/- 3.43% |

## 8. Phase 3 — Leave-One-Feature-Out Ablation (`mode=baseline`, `seed=42`)
| Feature Removed | Acc | Delta Acc | Macro F1 | FPR | Per-Class F1 `[C / B / P / N]` |
|---|---:|---:|---:|---:|---|
| `NONE (all 7)` | 89.00% | +0.00% | 89.18% | 9.33% | — |
| `global_mean_power` | 89.00% | +0.00% | 89.17% | 9.33% | `[82 / 88 / 99 / 88]` |
| `global_std_power` | 88.67% | -0.33% | 88.81% | 8.00% | `[83 / 88 / 99 / 86]` |
| `pilot_data_ratio` | 83.33% | -5.67% | 83.63% | 14.67% | `[76 / 87 / 85 / 86]` |
| `median_sc_power` | 90.00% | +1.00% | 90.12% | 5.33% | `[85 / 91 / 99 / 87]` |
| `max_to_median_ratio` | 88.00% | -1.00% | 88.07% | 10.67% | `[83 / 86 / 99 / 84]` |
| `sc_power_variance` | 88.33% | -0.67% | 88.52% | 9.33% | `[81 / 88 / 99 / 86]` |
| `flagged_sc_ratio` | 88.33% | -0.67% | 88.46% | 12.00% | `[81 / 88 / 99 / 86]` |

Raw outputs are stored in `docs/validation_results.json`.
