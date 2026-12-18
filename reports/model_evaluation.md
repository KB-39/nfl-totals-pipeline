# v4.2 Totals Model & Orthogonal Alpha Evaluation

## Raw Football Accuracy (2026 Holdout: 209 games)
| Model | RMSE |
|-------|:----:|
| **Naive Baseline** | 14.5785 |
| **v4.2 Learned Ensemble** (`alpha=1000.0`, Ridge `1.00` / GBT `0.00`) | **14.3443** |
| **Market Closing Total (Reference)** | 13.5039 |

## 🔬 Orthogonal Market Alpha Test (`e_B = Proj - E[Proj | Market_Line]`)
*Tests whether the model adds genuine predictive signal **on top of** NFL closing totals without shrinkage bias:*

| Sample | Pearson `r` | `p-value` | All Games O/U | Strong `|e_B| >= 1.5` |
|--------|:-----------:|:---------:|:-------------:|:---------------------:|
| **2022–2025 OOF (1079 games)** | `+0.0302` | `0.3219` | **557–522** (51.6%) | **268–247** (52.0%) |
| **2026 Holdout (209 games)** | `-0.1104` | `0.1114` | **102–107** (48.8%) | **46–47** (49.5%) |

- **Calibrator Logit Slope:** `+0.0079` (✅ Positive Signal)
