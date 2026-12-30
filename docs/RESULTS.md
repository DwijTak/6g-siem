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
