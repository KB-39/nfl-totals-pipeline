# v4.2 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 223 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.4570 |
| **v4.2 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.2130** |
| **Market Closing Total (Reference)** | 13.2810 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
*Tests whether the model adds genuine predictive signal **on top of** NFL closing totals without shrinkage bias:*

| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (223 games)** | `-0.1235` | `0.0657` | **108–115** (48.4%) | **48–53** (47.5%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
