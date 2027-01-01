# v5.0 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 241 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.4134 |
| **v5.0 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.2375** |
| **Market Closing Total (Reference)** | 13.2618 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (241 games)** | `-0.1395` | `0.0304` | **117–124** (48.5%) | **55–61** (47.4%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
