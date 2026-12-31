# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1327 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2243` • `LogLoss: 0.6384` • `ECE: 4.15%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 325 | 52.3% | **46.8%** (152–173) | -5.6% |
| 55%–62% | 381 | 58.3% | **63.0%** (240–141) | +4.7% |
| 62%–70% | 299 | 65.7% | **60.9%** (182–117) | -4.8% |
| 70%+ | 317 | 77.1% | **78.5%** (249–68) | +1.5% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1161 | 37.5¢ | 36.8% | `-1.55%` | `-5.33%` |
| `>= +4%` EV | 1000 | 36.3¢ | 35.3% | `-2.21%` | `-6.09%` |
| `>= +6%` EV | 844 | 35.2¢ | 33.3% | `-4.71%` | `-8.61%` |
| `>= +8%` EV | 695 | 34.8¢ | 34.7% | `+0.34%` | `-3.80%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **248–202** | 55.1% | `+5.2%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **147–141** | 51.0% | `-2.6%` |
| Strong (3.5–4.9 pts) | **95–116** | 45.0% | `-14.0%` |
| Extreme (5.0+ pts) | **185–155** | 54.4% | `+3.9%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **280–271** | 50.8% | `-3.0%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = -0.0001` (`p = 0.9981`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **245–260** | 48.5% | `-7.4%` |
| Moderate (2.0–3.4 pts) | **165–179** | 48.0% | `-8.4%` |
| Strong (3.5–4.9 pts) | **105–105** | 50.0% | `-4.5%` |
| Extreme (5.0+ pts) | **128–132** | 49.2% | `-6.0%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **233–237** | 49.6% | `-5.4%` |
