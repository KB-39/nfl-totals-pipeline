# v4.2 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 208 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.6049 |
| **v4.2 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.3787** |
| **Market Closing Total (Reference)** | 13.5359 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
*Tests whether the model adds genuine predictive signal **on top of** NFL closing totals without shrinkage bias:*

| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (208 games)** | `-0.1117` | `0.1082` | **101–107** (48.6%) | **45–47** (48.9%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
