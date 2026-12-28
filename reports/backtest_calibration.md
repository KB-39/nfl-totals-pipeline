# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1326 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2245` • `LogLoss: 0.6386` • `ECE: 2.68%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 333 | 52.4% | **51.7%** (172–161) | -0.7% |
| 55%–62% | 365 | 58.3% | **61.9%** (226–139) | +3.6% |
| 62%–70% | 310 | 65.6% | **61.0%** (189–121) | -4.6% |
| 70%+ | 313 | 77.1% | **78.9%** (247–66) | +1.8% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1171 | 37.6¢ | 36.7% | `-1.82%` | `-5.58%` |
| `>= +4%` EV | 1006 | 36.2¢ | 35.3% | `-2.07%` | `-5.96%` |
| `>= +6%` EV | 847 | 35.5¢ | 33.9% | `-3.98%` | `-7.87%` |
| `>= +8%` EV | 700 | 34.8¢ | 33.6% | `-2.82%` | `-6.83%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **243–192** | 55.9% | `+6.6%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **149–158** | 48.5% | `-7.3%` |
| Strong (3.5–4.9 pts) | **102–104** | 49.5% | `-5.5%` |
| Extreme (5.0+ pts) | **180–161** | 52.8% | `+0.8%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **282–265** | 51.6% | `-1.6%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = -0.0005` (`p = 0.9846`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **244–259** | 48.5% | `-7.4%` |
| Moderate (2.0–3.4 pts) | **167–179** | 48.3% | `-7.9%` |
| Strong (3.5–4.9 pts) | **105–105** | 50.0% | `-4.5%` |
| Extreme (5.0+ pts) | **127–132** | 49.0% | `-6.4%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **232–237** | 49.5% | `-5.6%` |
