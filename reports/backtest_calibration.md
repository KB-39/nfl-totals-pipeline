# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1317 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2236` • `LogLoss: 0.6368` • `ECE: 2.61%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 313 | 52.4% | **48.9%** (153–160) | -3.5% |
| 55%–62% | 363 | 58.1% | **60.9%** (221–142) | +2.8% |
| 62%–70% | 313 | 65.5% | **62.0%** (194–119) | -3.5% |
| 70%+ | 323 | 77.3% | **78.0%** (252–71) | +0.7% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1156 | 38.0¢ | 37.5% | `-0.79%` | `-4.56%` |
| `>= +4%` EV | 989 | 36.8¢ | 36.5% | `-0.29%` | `-4.19%` |
| `>= +6%` EV | 825 | 36.0¢ | 35.5% | `-0.57%` | `-4.55%` |
| `>= +8%` EV | 659 | 35.6¢ | 35.7% | `+0.99%` | `-3.09%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **244–212** | 53.5% | `+2.2%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **149–135** | 52.5% | `+0.2%` |
| Strong (3.5–4.9 pts) | **105–113** | 48.2% | `-8.0%` |
| Extreme (5.0+ pts) | **174–149** | 53.9% | `+2.8%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **279–262** | 51.6% | `-1.5%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = +0.0006` (`p = 0.9833`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **243–256** | 48.7% | `-7.0%` |
| Moderate (2.0–3.4 pts) | **167–178** | 48.4% | `-7.6%` |
| Strong (3.5–4.9 pts) | **104–104** | 50.0% | `-4.5%` |
| Extreme (5.0+ pts) | **126–131** | 49.0% | `-6.4%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **230–235** | 49.5% | `-5.6%` |
