# v5.0 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 240 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.3720 |
| **v5.0 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.2002** |
| **Market Closing Total (Reference)** | 13.2564 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (240 games)** | `-0.1350` | `0.0366` | **117–123** (48.8%) | **55–60** (47.8%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
