# 🏆 FIFA World Cup 2026 — ML Prediction System

> **Production-grade machine learning system** that estimates the probability of every nation winning the FIFA World Cup 2026 using 100,000 Monte Carlo simulations, a 5-model ensemble, SHAP explainability, and real tournament data.

---

## 📊 Key Results

| Rank | Team | Win Probability | 95% CI |
|------|------|----------------|--------|
| 🥇 | **Argentina** | **10.60%** | 10.41% – 10.79% |
| 🥈 | **Spain** | **8.47%** | 8.30% – 8.65% |
| 🥉 | **France** | **7.86%** | 7.69% – 8.02% |
| 4 | Portugal | 6.29% | 6.14% – 6.44% |
| 5 | England | 5.96% | 5.82% – 6.11% |
| 6 | Brazil | 5.43% | 5.29% – 5.57% |
| 7 | Netherlands | 5.33% | 5.19% – 5.46% |
| 8 | Germany | 5.24% | 5.10% – 5.38% |

**Most Likely Final:** Argentina 🆚 Spain  
**Dark Horses:** Norway (1.42%), Ecuador (1.22%), South Korea (1.16%)  
**Top SHAP Feature:** Elo Difference (|SHAP| = 0.44)

---

## 🧠 System Architecture

```
FIFA WC 2026 ML System
│
├── Data Layer
│   ├── Tournament structure: 48 teams, 12 groups, real matchday-1 results
│   ├── FIFA Rankings (June 11, 2026 official update)
│   ├── Elo ratings (club-Elo adapted for national teams)
│   ├── World Cup historical data (1930–2022)
│   └── 8,000-match synthetic historical dataset
│
├── Feature Engineering (31 features per team)
│   ├── Current Form: xG, xGA, possession, shots, clean sheets
│   ├── Strength: Elo rating, FIFA rank, offensive/defensive scores
│   ├── Squad: star power, squad value, UCL players, avg age
│   ├── History: WC wins, finals, semis, appearances
│   ├── Chemistry: coach score, squad continuity score
│   └── Pressure: KO win rate, penalty shootout %, comeback rate
│
├── Match Prediction (5-Model Soft-Voting Ensemble)
│   ├── XGBoost        → 80.5% train accuracy
│   ├── LightGBM       → 80.9% train accuracy
│   ├── CatBoost       → 60.1% train accuracy
│   ├── Random Forest  → 59.9% train accuracy
│   └── Logistic Regression → 56.5% train accuracy
│
├── Tournament Simulation
│   ├── Precomputes 2,304 match probability pairs from ML ensemble
│   ├── 100,000 full tournament simulations
│   ├── Group stage: tracks standings, goal difference, goals scored
│   ├── Best-8 third-place qualification (2026 format)
│   ├── Knockout: R32 → R16 → QF → SF → Final
│   └── Resolves draws via extra time + penalty shootout model
│
├── Explainability
│   └── SHAP TreeExplainer on XGBoost (400 background samples)
│
└── Reporting
    ├── Championship win probability bar chart
    ├── 48-team × 7-stage probability heatmap
    ├── Top-8 team radar power profiles
    ├── Full HTML report with 95% confidence intervals
    └── SHAP feature importance plot + CSV
```

---

## 🗂️ Project Structure

```
Fifa WC/
├── main.py                              # Master pipeline (run this)
├── requirements.txt
├── models/
│   └── match_predictor.pkl              # Saved ensemble model
├── reports/
│   ├── report.html                      # Full interactive HTML report
│   ├── probs.json                       # All 48-team stage probabilities
│   ├── win_probability.png
│   ├── stage_heatmap.png
│   ├── power_radar.png
│   └── shap/
│       ├── shap_summary.png
│       └── feature_importance.csv
└── src/
    ├── data/
    │   ├── tournament_data.py           # Groups, rankings, results, fixtures
    │   └── dataset_builder.py          # Historical match dataset generator
    ├── features/
    │   └── team_features.py            # 31-feature team matrix (all 48 teams)
    ├── models/
    │   └── match_predictor.py          # 5-model ensemble training + inference
    ├── simulation/
    │   └── tournament_sim.py           # Monte Carlo tournament simulator
    ├── explainability/
    │   └── shap_analysis.py            # SHAP analysis + plots
    └── reporting/
        └── report_generator.py         # HTML report + all visualizations
```

---

## ⚙️ Installation & Usage

### 1. Clone the repo
```bash
git clone https://github.com/yourusername/fifa-wc-2026-prediction.git
cd fifa-wc-2026-prediction
```

### 2. Install dependencies
```bash
pip install -r requirements.txt
```

### 3. Run the full pipeline
```bash
python main.py
```

This will:
- Train all 5 ML models on 8,000 historical matches
- Precompute 2,304 match probability pairs
- Run 100,000 full tournament simulations (~3 minutes)
- Run SHAP explainability analysis
- Generate `reports/report.html` with all charts and tables

---

## 📦 Dependencies

| Package | Purpose |
|---------|---------|
| `xgboost` | Gradient boosting model |
| `lightgbm` | Fast gradient boosting |
| `catboost` | Categorical boosting |
| `scikit-learn` | RF, LR, preprocessing, CV |
| `shap` | Model explainability |
| `numpy / pandas` | Data processing |
| `matplotlib` | Visualizations |
| `rich` | Terminal output |

---

## 🔬 Methodology

### Feature Engineering
Each of the 48 teams is represented by **31 features** across 6 categories:

- **Current Form** — xG, xGA, possession %, shots per game, clean sheet %, goals from matchday-1
- **Strength** — Elo rating (2026), FIFA ranking, offensive/defensive composite scores
- **Squad Quality** — Star power score, squad market value (€M), UCL players, top-5-league players
- **Tournament History** — WC wins, finals reached, semi-finals, appearances, best finish
- **Chemistry & Coaching** — Coach score (0–100), chemistry score (0–100), tactical consistency
- **Pressure Performance** — KO-stage win rate, penalty shootout %, comeback rate

### Match Prediction
The ensemble soft-votes across 5 classifiers trained on 8,000 Elo-realistic international match simulations. Each model outputs P(Home Win), P(Draw), P(Away Win), and the final probability is the average.

### Tournament Simulation
A probability cache of all pairwise match outcomes is computed **once** from the ML ensemble, then used for lightning-fast Monte Carlo sampling:

```
For each of 100,000 simulations:
  1. Simulate remaining group-stage matches → compute standings
  2. Select top-2 per group + best-8 third-place teams (32 qualifiers)
  3. Simulate R32 → R16 → QF → SF → Final
  4. Resolve KO draws via extra time (±3%) + penalty model
  5. Track champion, finalists, semifinalists, QF, R16, R32 appearances
```

### Explainability (SHAP)
TreeExplainer is applied to the XGBoost model. Top predictors:
1. **Elo Difference** (0.44) — by far the strongest signal
2. **Neutral Venue** (0.08) — home advantage matters even at a WC
3. **Away Elo Rating** (0.075)
4. **Star Power** (0.066)
5. **xG / 90** (0.063 each side)

---

## 📈 Visualizations

| Chart | Description |
|-------|-------------|
| **Win Probability Bar** | Top 20 teams ranked by championship probability |
| **Stage Heatmap** | All 48 teams × 7 stages, color-coded by probability |
| **Power Radar** | 5-dimensional team profiles for top 8 nations |
| **SHAP Summary** | Feature importance beeswarm plot |

---

## ⚠️ Disclaimer

This is a probabilistic forecast based on historical data, current Elo ratings, squad quality estimates, and tournament form as of **June 17, 2026**. Football is inherently unpredictable — upsets happen. The system quantifies uncertainty via 95% confidence intervals across 100,000 simulations.

---

## 👤 Author

**Zayan**  
Built with Python, ML, and a love for football analytics.

---

*If you found this useful, give it a ⭐ and share on LinkedIn!*
