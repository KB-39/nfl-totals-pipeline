# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1312 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2237` • `LogLoss: 0.6370` • `ECE: 2.39%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 313 | 52.4% | **48.9%** (153–160) | -3.5% |
| 55%–62% | 369 | 58.2% | **61.2%** (226–143) | +3.0% |
| 62%–70% | 308 | 65.6% | **62.7%** (193–115) | -2.9% |
| 70%+ | 317 | 77.4% | **77.3%** (245–72) | -0.1% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1150 | 37.8¢ | 37.6% | `-0.24%` | `-4.04%` |
| `>= +4%` EV | 987 | 36.7¢ | 36.1% | `-1.27%` | `-5.14%` |
| `>= +6%` EV | 832 | 35.8¢ | 35.0% | `-1.67%` | `-5.63%` |
| `>= +8%` EV | 657 | 35.6¢ | 35.8% | `+1.46%` | `-2.64%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **240–202** | 54.3% | `+3.7%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **157–142** | 52.5% | `+0.2%` |
| Strong (3.5–4.9 pts) | **101–112** | 47.4% | `-9.5%` |
| Extreme (5.0+ pts) | **172–150** | 53.4% | `+2.0%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **273–262** | 51.0% | `-2.6%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = +0.0017` (`p = 0.9514`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **243–255** | 48.8% | `-6.8%` |
| Moderate (2.0–3.4 pts) | **166–178** | 48.3% | `-7.9%` |
| Strong (3.5–4.9 pts) | **104–103** | 50.2% | `-4.1%` |
| Extreme (5.0+ pts) | **126–129** | 49.4% | `-5.7%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **230–232** | 49.8% | `-5.0%` |
