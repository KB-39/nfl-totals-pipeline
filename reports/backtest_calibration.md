# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1327 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2243` • `LogLoss: 0.6384` • `ECE: 4.06%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 324 | 52.3% | **47.2%** (153–171) | -5.1% |
| 55%–62% | 379 | 58.3% | **62.5%** (237–142) | +4.2% |
| 62%–70% | 300 | 65.6% | **60.3%** (181–119) | -5.3% |
| 70%+ | 319 | 77.0% | **78.7%** (251–68) | +1.7% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1167 | 37.6¢ | 36.8% | `-1.65%` | `-5.43%` |
| `>= +4%` EV | 1000 | 36.3¢ | 35.5% | `-1.59%` | `-5.50%` |
| `>= +6%` EV | 843 | 35.2¢ | 33.2% | `-5.03%` | `-8.91%` |
| `>= +8%` EV | 699 | 34.8¢ | 34.5% | `-0.08%` | `-4.21%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **246–206** | 54.4% | `+3.9%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **146–144** | 50.3% | `-3.9%` |
| Strong (3.5–4.9 pts) | **96–110** | 46.6% | `-11.0%` |
| Extreme (5.0+ pts) | **184–157** | 54.0% | `+3.0%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **280–267** | 51.2% | `-2.3%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = +0.0002` (`p = 0.9956`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **244–260** | 48.4% | `-7.6%` |
| Moderate (2.0–3.4 pts) | **167–179** | 48.3% | `-7.9%` |
| Strong (3.5–4.9 pts) | **105–105** | 50.0% | `-4.5%` |
| Extreme (5.0+ pts) | **127–132** | 49.0% | `-6.4%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **232–237** | 49.5% | `-5.6%` |
