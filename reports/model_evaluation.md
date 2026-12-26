# v5.0 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 228 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.3565 |
| **v5.0 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.1231** |
| **Market Closing Total (Reference)** | 13.1761 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (228 games)** | `-0.1245` | `0.0605` | **110–118** (48.2%) | **50–55** (47.6%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
