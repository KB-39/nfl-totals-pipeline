# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1328 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2239` • `LogLoss: 0.6374` • `ECE: 3.16%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 326 | 52.4% | **48.8%** (159–167) | -3.6% |
| 55%–62% | 365 | 58.2% | **61.4%** (224–141) | +3.1% |
| 62%–70% | 310 | 65.6% | **61.0%** (189–121) | -4.6% |
| 70%+ | 322 | 77.2% | **78.6%** (253–69) | +1.4% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1173 | 37.8¢ | 37.4% | `-0.61%` | `-4.40%` |
| `>= +4%` EV | 1000 | 36.4¢ | 35.3% | `-2.49%` | `-6.35%` |
| `>= +6%` EV | 844 | 35.3¢ | 34.0% | `-2.93%` | `-6.89%` |
| `>= +8%` EV | 693 | 34.9¢ | 34.8% | `+0.54%` | `-3.61%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **245–210** | 53.8% | `+2.8%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **145–144** | 50.2% | `-4.2%` |
| Strong (3.5–4.9 pts) | **95–108** | 46.8% | `-10.7%` |
| Extreme (5.0+ pts) | **186–157** | 54.2% | `+3.5%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **281–265** | 51.5% | `-1.7%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = -0.0011` (`p = 0.9677`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **245–260** | 48.5% | `-7.4%` |
| Moderate (2.0–3.4 pts) | **165–180** | 47.8% | `-8.7%` |
| Strong (3.5–4.9 pts) | **105–105** | 50.0% | `-4.5%` |
| Extreme (5.0+ pts) | **128–132** | 49.2% | `-6.0%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **233–237** | 49.6% | `-5.4%` |
