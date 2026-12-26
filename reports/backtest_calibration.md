# 🔬 v5.1 Drive-Level Simulation & Calibration Audit (2022–2026)

*Strictly causal out-of-sample drive-level simulations across **1315 completed NFL games**.*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*`win_probability` reliability (`Brier: 0.2237` • `LogLoss: 0.6369` • `ECE: 2.99%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 328 | 52.5% | **49.4%** (162–166) | -3.1% |
| 55%–62% | 356 | 58.3% | **61.5%** (219–137) | +3.2% |
| 62%–70% | 295 | 65.4% | **60.7%** (179–116) | -4.7% |
| 70%+ | 331 | 77.1% | **78.2%** (259–72) | +1.1% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1153 | 38.0¢ | 37.6% | `-0.44%` | `-4.22%` |
| `>= +4%` EV | 994 | 36.8¢ | 36.4% | `-0.56%` | `-4.45%` |
| `>= +6%` EV | 843 | 36.1¢ | 35.0% | `-2.40%` | `-6.30%` |
| `>= +8%` EV | 671 | 35.4¢ | 35.5% | `+1.18%` | `-2.94%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **240–206** | 53.8% | `+2.7%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **144–148** | 49.3% | `-5.9%` |
| Strong (3.5–4.9 pts) | **102–105** | 49.3% | `-5.9%` |
| Extreme (5.0+ pts) | **178–156** | 53.3% | `+1.7%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **280–261** | 51.8% | `-1.2%` |

---

## 3. 🔢 Totals Monte Carlo Drive-Level Audit (Closing Line Reference)
*Pace $	imes$ Drive Efficiency simulation vs. Market Closing Line: `r = +0.0018` (`p = 0.9480`).*

| Edge Bucket (`|Sim_Total - Line|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **243–255** | 48.8% | `-6.8%` |
| Moderate (2.0–3.4 pts) | **167–178** | 48.4% | `-7.6%` |
| Strong (3.5–4.9 pts) | **104–104** | 50.0% | `-4.5%` |
| Extreme (5.0+ pts) | **126–130** | 49.2% | `-6.0%` |
| **Simulated Discrepancies (>= 3.5 pts)** | **230–234** | 49.6% | `-5.4%` |
