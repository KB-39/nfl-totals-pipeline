# 🔬 v5.0 Walk-Forward Backtest & Calibration Audit (2022–2026)

*Strictly out-of-sample season-blocked predictions across **1311 completed NFL games** (zero future leakage).*

---

## 1. 🏆 Moneyline Calibration & Prediction Market (+EV) Simulation
*Evaluates whether `win_probability` is properly calibrated for Kalshi & Polymarket binary contract pricing (`Brier: 0.2236` • `LogLoss: 0.6369` • `Calibration Error (ECE): 2.31%`).*

### Probability Reliability Curve
| Model Win Prob Bin | Games | Expected Avg | Actual Win Rate | Calibration Diff |
|:------------------:|:-----:|:------------:|:---------------:|:----------------:|
| 50%–55% | 309 | 52.3% | **49.8%** (154–155) | -2.5% |
| 55%–62% | 377 | 58.3% | **61.3%** (231–146) | +3.0% |
| 62%–70% | 300 | 65.6% | **62.0%** (186–114) | -3.6% |
| 70%+ | 320 | 77.3% | **77.5%** (248–72) | +0.2% |

### Simulated Prediction Market ROI (Model Prob vs. Closing Market Implied ML)
*Assumes buying binary YES shares at closing market implied price (`0¢` limit fill vs `+1.5¢` spread/fee).*

| Min EV Edge Filter | Trades | Avg Share Price | Actual Win % | Maker ROI (`0¢`) | Taker ROI (`+1.5¢`) |
|:------------------:|:------:|:---------------:|:------------:|:----------------:|:-------------------:|
| `>= +2%` EV | 1141 | 38.0¢ | 37.4% | `-0.94%` | `-4.70%` |
| `>= +4%` EV | 983 | 36.9¢ | 36.4% | `-0.76%` | `-4.64%` |
| `>= +6%` EV | 828 | 35.9¢ | 35.0% | `-1.85%` | `-5.79%` |
| `>= +8%` EV | 658 | 35.6¢ | 36.2% | `+2.52%` | `-1.63%` |

---

## 2. 📐 Spreads Walk-Forward ATS Audit (Closing Line Reference)
*Tests whether raising the actionable cutoff from `2.0` to **`3.5 pts`** cuts vig-losing noise.*

| Edge Bucket (`|equiv_diff|`) | ATS Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **236–211** | 52.8% | `+0.8%` |
| Moderate (2.0–3.4 pts) [FILTERED] | **147–138** | 51.6% | `-1.5%` |
| Strong (3.5–4.9 pts) | **107–117** | 47.8% | `-8.8%` |
| Extreme (5.0+ pts) | **170–149** | 53.3% | `+1.7%` |
| **ALL ACTIONABLE (>= 3.5 pts)** | **277–266** | 51.0% | `-2.6%` |

---

## 3. 🔢 Totals Walk-Forward O/U Audit (Closing Line Reference)
*Orthogonal closing-line correlation across 1303 games: `r = -0.0012` (`p = 0.9654`).*

| Edge Bucket (`|equiv_diff|`) | O/U Record | Win % | `-110` Book ROI |
|:-----------------------------|:----------:|:-----:|:---------------:|
| Noise (< 2.0 pts) | **321–301** | 51.6% | `-1.5%` |
| Moderate (2.0–3.4 pts) | **192–153** | 55.7% | `+6.2%` |
| Strong (3.5–4.9 pts) | **89–106** | 45.6% | `-12.9%` |
| Extreme (5.0+ pts) | **62–79** | 44.0% | `-16.1%` |
| **Strong + Extreme (>= 3.5 pts)** | **151–185** | 44.9% | `-14.2%` |
