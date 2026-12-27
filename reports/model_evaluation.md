# v5.0 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 230 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.3978 |
| **v5.0 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.1746** |
| **Market Closing Total (Reference)** | 13.1717 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (230 games)** | `-0.1356` | `0.0399` | **110–120** (47.8%) | **50–57** (46.7%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
